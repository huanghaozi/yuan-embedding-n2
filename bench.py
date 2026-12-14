"""Single-NUMA, full-length throughput sweep. Python standard library only."""
import argparse, ctypes, json, os, platform, statistics, subprocess, time, sys, tarfile, tempfile
from pathlib import Path
from quality import measure, read, passes
from workdir import workdir

def check(condition,message):
    if not condition:
        raise SystemExit(message)

def system_info(node):
    check(platform.machine()=='aarch64','Use native Linux ARM64.')
    flags=set(next(line for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('Features')).split()[2:])
    check({'i8mm','asimdhp'}<=flags,'Need Arm I8MM and FP16 arithmetic.')
    cpus=sorted(cpu for cpu in os.sched_getaffinity(0)
                if node<0 or Path(f'/sys/devices/system/node/node{node}/cpu{cpu}').exists())
    check(cpus,'No allowed CPUs on this node.')
    bins=[]
    vl=None
    if 'sve2' in flags:
        libc=ctypes.CDLL(None)
        vl=libc.prctl(51,0,0,0,0)&65535
        # Preserve 128-bit SVE on every exec, including when the kernel default is wider.
        check((libc.prctl(50,16|(1<<17),0,0,0)&65535)==16,'Cannot set 128-bit SVE VL.')
        if 'svei8mm' in flags:
            bins.append('yuan-n2')
        bins.append('yuan-hybrid')
    else:
        check(node<0,'SVE2 not visible in guest. Use --local for the tablet only.')
        bins.append('yuan-arm')
    info=dict(cpu_ids=cpus,node=node,features=sorted(flags),initial_sve_vl_bytes=vl,bins=bins,
              kernel=platform.release(),python=sys.version)
    for f in ('/sys/fs/cgroup/cpu.max','/sys/fs/cgroup/cpuset.mems.effective'):
        if Path(f).is_file():info[f]=Path(f).read_text().strip()
    return info

def params(binary,w,t,pv=8,block=64,kc=0):
    return dict(binary=binary,workers=w,threads=t,pv=pv,block=block,kc=kc)

def command(config,node,space):
    exe=config['binary']
    check(exe in ('yuan-n2','yuan-hybrid','yuan-arm'),'Unknown binary')
    cmd=['./'+exe,'--output-space',space]
    if node>=0:cmd+=['--node',str(node)]
    for key in ['workers','threads','pv','block','kc']:
        cmd.extend(['--'+key,str(int(config[key]))])
    return cmd

def dump(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

def shortlist(trials,refined):
    # Retain the best concurrency trial even if two cache variants for another
    # team layout were briefly faster. Confirm with alternating long runs.
    picks=[r['config'] for r in sorted(refined,key=lambda r:-r['rps'])[:2]]
    leader=max(trials,key=lambda r:r['rps'])['config']
    if leader not in picks:picks.append(leader)
    return picks

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','tune','encode'])
    p.add_argument('--node',type=int,default=0)
    p.add_argument('--output-space',choices=('projected','gguf-mean'),default='gguf-mean')
    p.add_argument('--local',action='store_true',help='tablet functional tests, no NUMA claims')
    p.add_argument('--ids',type=Path)
    p.add_argument('--text',type=Path,help='UTF-8, one request per physical line')
    p.add_argument('--out',type=Path)
    p.add_argument('--config',type=Path)
    p.add_argument('--cores',type=int,default=16)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--repeat',type=int,default=4)
    a=p.parse_args()
    check(a.node>=0 and 1<=a.cores<=16 and a.rounds>=1 and a.repeat>=1,'Invalid node, cores, repeat or rounds')
    node=-1 if a.local else a.node
    info=system_info(node)
    bins=info['bins']
    cores=min(len(info['cpu_ids']),a.cores)
    for exe in bins:
        Path(exe).chmod(0o755)
    if a.mode=='encode':
        check(bool(a.ids)!=bool(a.text) and a.out and (a.ids or a.text).is_file(),
              'Pass --ids input.ids or --text input.txt and --out output.bin')
        check(not a.out.exists(),'Output already exists.')
        best=a.config or Path(f'best-node{node}.json')
        default_pv=8 if a.output_space=='gguf-mean' else 15
        conf=json.loads(best.read_text())['config'] if best.is_file() else params(bins[0],cores,1,default_pv)
        check(not a.config or best.is_file(),'Config not found')
        check(conf['binary'] in bins,'Selected binary is not supported on this CPU')
        with tempfile.TemporaryDirectory(dir=workdir()) as work:
            ids=a.ids
            if a.text:
                from text_ids import convert
                ids=Path(work)/'input.ids'
                convert(a.text,ids)
            subprocess.run(command(conf,node,a.output_space)+['--ids',str(ids),'--out',str(a.out)],check=True)
        return

    folder=workdir()/(time.strftime('results-%Y%m%d-%H%M%S')+f'-{os.getpid()}')
    folder.mkdir()
    print('Results',folder,flush=True)
    dump(folder/'system.json',info)
    for exe in bins:subprocess.run(['./'+exe,'--test'],check=True)
    nfull=len(Path('full.ids').read_text().splitlines())
    check(nfull==24,'expected 24 full-length cases')
    shape=[(cores//t,t) for t in (1,2,4,8,16) if cores%t==0]
    w0,t0=min(shape,key=lambda wt:abs(wt[1]-2))
    records=[]
    def run(conf,stage,rep=1,save=False,short=False):
        idx=len(records)
        vec=folder/'current.bin'
        trace=folder/f'{idx:03d}.csv'
        cmd=command(conf,node,a.output_space)+['--ids','short.ids' if short else 'full.ids',
             '--warmup','0' if short else '1','--repeat',str(rep),'--trace',str(trace)]
        if not short:cmd+=['--full']
        if save:cmd+=['--out',str(vec)]
        # Observe anonymous pages in the guest separately from the binding request.
        placement={}
        with subprocess.Popen(cmd,text=True,stdout=subprocess.PIPE) as proc:
            if node>=0 and stage=='final':
                try:
                    output,_=proc.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    try:
                        maps=Path(f'/proc/{proc.pid}/numa_maps').read_text().splitlines()
                        for line in maps:
                            if ' anon=' not in line or ' file=' in line:continue
                            for field in line.split():
                                name,_,value=field.partition('=')
                                if name.startswith('N') and name[1:].isdecimal() and value.isdecimal():
                                    placement[name]=placement.get(name,0)+int(value)
                    except OSError:pass
                    output,_=proc.communicate()
            else:output,_=proc.communicate()
            check(proc.returncode==0,f'engine failed, status {proc.returncode}')
        row=json.loads(output)
        if placement:row['anonymous_pages']=placement
        check(row['n']==(16 if short else nfull)*rep,'invalid request count')
        if not short:check(row['tokens']==512*row['n'],'invalid token count')
        check(row['cpus']==info['cpu_ids'][:conf['threads']*conf['workers']],'CPU mismatch')
        row.update(config=conf,stage=stage,trace=trace.name,output_space=a.output_space)
        if save:
            ref=read(('short' if short else 'full')+('.mean' if a.output_space=='gguf-mean' else '')+'.fp32')
            actual=read(vec)
            check(len(actual)==len(ref)*rep,'wrong output shape')
            for i in range(1,rep):
                check(actual[i*len(ref):(i+1)*len(ref)]==actual[:len(ref)],'non-repeatable output')
            row['quality']=measure(ref,actual[:len(ref)],short)
            row['pass']=passes(row['quality'])
            vec.unlink()
        records.append(row)
        with open(folder/'trials.jsonl','a') as log:print(json.dumps(row),file=log)
        print(stage,conf,round(row['rps'],3),'req/s',round(row['p95_ms'],1),'ms p95',
              row.get('quality',''),flush=True)
        return row

    qualified=[]
    for exe in bins:
        for pv in (8,15,16):
            c=params(exe,w0,t0,pv)
            short=run(c,'short-check',save=True,short=True)
            long=run(c,'full-check',save=True)
            if short['pass'] and long['pass']:qualified.append(long)
    check(qualified,'All profiles failed quality checks. Inspect trials.jsonl.')
    if a.mode=='check':
        print('Passed profiles',len(qualified),'of',3*len(bins))
        return
    # Keep the best verified PV setting per ISA. Use 48 requests to balance 16 workers.
    trials=[]
    for exe in bins:
        choices=[r for r in qualified if r['config']['binary']==exe]
        if not choices:continue
        pv=max(choices,key=lambda r:r['rps'])['pv']
        for w,t in shape:
            trials.append(run(params(exe,w,t,pv),'concurrency',2))
    trials.sort(key=lambda r:-r['rps'])
    refined=[]
    for row in trials[:2]:
        c=row['config']
        for block,kc in [(64,0),(32,0),(128,0),(64,512),(64,1024)]:
            if block>max(64,512//c['threads']):continue
            refined.append(run(dict(c,block=block,kc=kc),'cache',2))
        for r in qualified:
            d=r['config']
            if d['binary']==c['binary'] and d['pv']!=c['pv']:
                refined.append(run(dict(c,pv=d['pv']),'attention',2))
    finalists=shortlist(trials,refined)
    finals=[]
    for z in range(a.rounds):
        for c in (finalists if z%2==0 else finalists[::-1]):
            r=run(c,'final',a.repeat,save=True)
            check(r['pass'],'Long run quality regression')
            finals.append(r)
    summary=[]
    for c in finalists:
        group=[r for r in finals if r['config']==c]
        med=statistics.median(r['rps'] for r in group)
        summary.append(dict(config=c,node=node,output_space=a.output_space,median_rps=med,median_tok_s=med*512,
            rps=[r['rps'] for r in group],p95_ms=[r['p95_ms'] for r in group],
            count_per_round=group[0]['n'],quality=group[0]['quality']))
    summary.sort(key=lambda r:-r['median_rps'])
    dump(folder/'summary.json',summary)
    dump(f'best-node{node}.json',summary[0])
    with tarfile.open(str(folder)+'.tar.gz','w:gz') as archive:
        archive.add(folder,arcname=folder.name)
    print('Best verified configuration',json.dumps(summary[0]),flush=True)
    print('Logs',str(folder)+'.tar.gz')

if __name__=='__main__':main()
