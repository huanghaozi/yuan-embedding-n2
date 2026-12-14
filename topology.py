"""Linux cpuset-aware discovery. No root, libnuma or numactl required."""
import ctypes
import json
import os
import platform
import re
from pathlib import Path

SYS=Path('/sys/devices/system/node')

def ranges(spec):
    result=set()
    for part in spec.strip().split(','):
        if not part:continue
        k,_,v=part.partition('-')
        lo,hi=int(k),int(v or k)
        if lo<0 or lo>hi or hi>1048575:raise ValueError('invalid CPU/node range')
        result.update(range(lo,hi+1))
    return result

def status(path):
    return dict(l.split(':',1) for l in Path(path).read_text().splitlines() if ':' in l)

def discover(spec='auto',root=SYS,allowed=None,mems=None):
    if allowed is None:allowed=os.sched_getaffinity(0)
    if mems is None:mems=ranges(status('/proc/self/status')['Mems_allowed_list'])
    eligible={}
    for p in root.glob('node[0-9]*'):
        if not p.name[4:].isdigit():continue
        node=int(p.name[4:])
        if node not in mems:continue
        cpus=ranges((p/'cpulist').read_text()) & set(allowed)
        if not cpus:continue
        if (p/'meminfo').exists():
            match=re.search(r'MemTotal:\s*(\d+)',(p/'meminfo').read_text())
            if match and int(match.group(1))==0:continue
        eligible[node]=sorted(cpus)
    chosen=set(eligible) if spec in ('auto','all') else ranges(spec)
    if not chosen or not chosen<=set(eligible):
        raise ValueError(f'No matching NUMA placement. Requested {spec}, eligible {sorted(eligible)}, '
                         f'CPU affinity {sorted(allowed)}, memory nodes {sorted(mems)}')
    return {node:eligible[node] for node in sorted(chosen)}

def binaries(local):
    if platform.machine()!='aarch64':raise ValueError('Linux ARM64 required')
    features=next(row for row in Path('/proc/cpuinfo').read_text().splitlines() if row.startswith('Features'))
    flags=set(features.split(':',1)[1].split())
    if not {'i8mm','asimdhp'}<=flags:raise ValueError('I8MM and FP16 required')
    if local:return ['yuan-arm']
    if 'sve2' not in flags:raise ValueError('SVE2 not exposed in this guest')
    libc=ctypes.CDLL(None)
    if (libc.prctl(50,16|(1<<17),0,0,0)&65535)!=16:
        raise ValueError('Unable to set inherited 128-bit SVE vector length')
    return (['yuan-n2'] if 'svei8mm' in flags else [])+['yuan-hybrid']

def plans(a):
    if a.local_shards:
        if a.nodes!='auto':raise ValueError('--local-shards is incompatible with --nodes')
        cpu=sorted(os.sched_getaffinity(0))
        count=a.local_shards
        if not 1<=count<=len(cpu):raise ValueError('invalid local shard count')
        topology={i:cpu[len(cpu)*i//count:len(cpu)*(i+1)//count] for i in range(count)}
    else:
        topology=discover(a.nodes)
    bins=binaries(a.local_shards)
    configs=[]
    for idx,cpus in topology.items():
        node=-1 if a.local_shards else idx
        saved=Path(f'best-node{node}.json')
        conf={}
        if node>=0 and saved.exists() and not a.no_tuning:
            r=json.loads(saved.read_text())
            if r['node']!=node:raise ValueError(f'node mismatch in {saved}')
            conf=r['config']
            if conf['binary'] not in bins:conf={}
        configs.append((idx,node,cpus,conf))
    # Kernel/precision must stay identical for the lifetime of the cache.
    tuned_pv={c.get('pv',8) for _,_,_,c in configs}
    pv=a.pv or (tuned_pv.pop() if len(tuned_pv)==1 else 8)
    tuned_bins={c.get('binary',bins[0]) for _,_,_,c in configs}
    exe=tuned_bins.pop() if len(tuned_bins)==1 else bins[0]
    if pv not in (8,15,16) or not os.access(exe,os.X_OK):raise ValueError('invalid engine or PV')
    plans=[]
    for idx,node,cpus,c in configs:
        count=len(cpus)
        if a.threads or a.workers:
            t=a.threads or min(16,count//a.workers)
            w=a.workers or count//t
        elif c and c['workers']*c['threads']==count:
            w,t=c['workers'],c['threads']
        else:
            t=2 if count%2==0 else 1
            w=count//t
        if not (1<=w<=64 and 1<=t<=16 and w*t<=count):
            raise ValueError(f'invalid team layout for {idx}, available CPUs {cpus}')
        plans.append(dict(index=idx,node=node,cpus=cpus[:w*t],binary=exe,workers=w,threads=t,
                          pv=pv,block=c.get('block',64),kc=c.get('kc',0)))
    allcpu=[cpu for plan in plans for cpu in plan['cpus']]
    if len(set(allcpu))!=len(allcpu):raise ValueError('NUMA CPU masks overlap')
    return plans

def placement(pid,plan):
    """Read back the thread masks and large anonymous mappings at startup."""
    proc=Path(f'/proc/{pid}')
    masks=[]
    for t in (proc/'task').iterdir():
        masks+=sorted(ranges(status(t/'status')['Cpus_allowed_list']))
    want=plan['cpus']
    if sorted(masks)!=sorted(want+[want[0]]):
        raise RuntimeError(f'Unexpected affinity {masks}, expected main CPU plus {want}')
    report=dict(thread_masks_verified=True,memory_policy='local-test',anonymous_pages=None)
    if plan['node']<0:return report
    report['memory_policy']='MPOL_BIND'
    try:lines=(proc/'numa_maps').read_text().splitlines()
    except OSError:return report
    pages={}
    for line in lines:
        if ' anon=' not in line or ' file=' in line:continue
        for node,n in re.findall(r'\bN(\d+)=(\d+)',line):
            pages[node]=pages.get(node,0)+int(n)
    if pages:
        report['anonymous_pages']=pages
        if pages.get(str(plan['node']),0)<.95*sum(pages.values()):
            raise RuntimeError(f'Insufficient local anonymous pages: {pages}')
    return report
