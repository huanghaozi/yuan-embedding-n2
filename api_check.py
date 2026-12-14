"""Run HTTP regression tests or cold-cache benchmarks on an isolated, private instance."""
import asyncio
import base64
import json
import math
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path
from gateway import Gateway,MODEL,options
from topology import plans,discover
from quality import measure,passes,read
from scheduler import Cache
from workdir import workdir

def require(ok,message):
    if not ok:raise RuntimeError(message)

def check_discovery():
    with tempfile.TemporaryDirectory(dir=workdir()) as tmp:
        root=Path(tmp)
        for n,cpus in [(0,'0-3,8-11'),(1,'4-7,12-15'),(2,'16-19'),(3,'')]:
            d=root/f'node{n}'
            d.mkdir()
            (d/'cpulist').write_text(cpus)
            (d/'meminfo').write_text(f'Node {n} MemTotal: 123456 kB')
        def test(spec,mems):return discover(spec,root,set(range(2,19)),set(mems))
        require(test('auto',[0,1,3])=={0:[2,3,8,9,10,11],1:[4,5,6,7,12,13,14,15]},'cpuset intersection')
        require(test('2',[0,2])=={2:[16,17,18]},'node selection')
        try:test('0-1',[0])
        except ValueError:pass
        else:raise RuntimeError('disallowed memory node accepted')
    cache=Cache(700,30)
    for k in (b'a',b'b'):cache.save(k,b'x')
    cache.get(b'a')
    cache.save(b'c',b'x')
    require(cache.get(b'b') is None and cache.get(b'a')==b'x','LRU failed')

class Client:
    def __init__(self,port):
        self.port=port

    async def call(self,path='/v1/embeddings',data=None,expect=200):
        reader,writer=await asyncio.open_connection('127.0.0.1',self.port)
        try:
            body=b'' if data is None else json.dumps(data,ensure_ascii=False,separators=(',',':')).encode()
            verb='GET' if data is None else 'POST'
            headers=(f'{verb} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n'
                     f'Connection: close\r\nContent-Length: {len(body)}\r\n\r\n').encode()
            writer.write(headers+body)
            await writer.drain()
            head=(await reader.readuntil(b'\r\n\r\n')).decode().splitlines()
            length=int(next(x.split(':')[1] for x in head if x.lower().startswith('content-length:')))
            response=json.loads(await reader.readexactly(length))
            require(int(head[0].split()[1])==expect,str(response)[:160])
            return response
        finally:writer.close()

    async def vectors(self,x):
        result=await self.call(data=dict(model=MODEL,input=x,dimensions=1024,encoding_format='base64'))
        rows=result['data']
        assert all(row['index']==i for i,row in enumerate(rows))
        data=[base64.b64decode(row['embedding']) for row in rows]
        require(all(len(v)==4096 for v in data),'invalid output length')
        return data

def corpus(name):
    return [[int(x) for x in row.split()] for row in Path(name+'.ids').read_text().splitlines()]

def reference(g,name):
    return read(name+('.mean' if g.args.output_space=='gguf-mean' else '')+'.fp32')

async def llama_checks(g,client,texts,rows,result):
    def binary(v):return struct.pack('<1024f',*v)
    model='old-yuan-Q8_0.gguf'
    items=[texts[1],texts[0],texts[1]]
    before=g.router.stats['computed_items']
    old=g.args.legacy_embedding
    g.args.legacy_embedding=False
    for path in ('/embedding','/embeddings','/v1/embeddings'):
        for field in ('input','content'):
            data=await client.call(path,{field:items,'model':model})
            if path=='/v1/embeddings' and field=='input':
                require(data['model']==model and data['usage']['total_tokens']==len(rows[0])+2*len(rows[1]),'OAI metadata')
                vectors=[binary(row['embedding']) for row in data['data']]
            else:
                require([r['index'] for r in data]==[0,1,2],'llama.cpp order')
                vectors=[binary(r['embedding'][0]) for r in data]
            require(vectors==[result[1],result[0],result[1]],'native and OpenAI vectors differ')
    pieces=await client.call('/tokenize',dict(content=texts[0],with_pieces=True,add_special=True))
    require([p['id'] for p in pieces['tokens']]==rows[0],'tokenize pieces')
    plain=await client.call('/tokenize',dict(content=texts[0]))
    require(await client.vectors(plain['tokens'])==[result[0]],'raw token ids')
    g.args.legacy_embedding=True
    legacy=await client.call('/embedding',dict(content=texts[0]))
    require(binary(legacy['embedding'])==result[0],'old single-object format')
    await client.call('/embedding',dict(content=items),400)
    g.args.legacy_embedding=old
    require(g.router.stats['computed_items']==before,'compatibility routes missed shared cache')
    for norm in (0,1,2,3,-1):
        key=dict(input=texts[0],embd_normalize=norm)
        native=await client.call('/embeddings',key)
        oai=await client.call(data=dict(**key,encoding_format='base64'))
        vector=native[0]['embedding'][0]
        require(binary(vector)==base64.b64decode(oai['data'][0]['embedding']),'encoding mismatch')
        if norm==-1:
            mag=math.sqrt(sum(x*x for x in vector))
            require(abs(mag-1)>.01 and max(abs(a/mag-b) for a,b in zip(vector,struct.unpack('<1024f',result[0])))<1e-6,'raw vector')
        elif norm==0:require(abs(max(map(abs,vector))-32760)<.01,'max normalization')
        else:require(abs(sum(abs(x)**norm for x in vector)-1)<1e-5,'p-norm')
    require(await client.vectors(texts[0])==[result[0]],'raw result polluted L2 cache')
    for body in ({},{'content':[]},{'input':'x','embd_normalize':-2},{'content':'x','encoding_format':'binary'}):
        err=await client.call('/embeddings',body,400)
        require(err['error']['code']==400,'error envelope')
    require((await client.call('/v1/health'))['status']=='ok','llama health')
    require((await client.call('/models'))['data'][0]['id']==g.args.alias,'model alias')
    print('PASS llama.cpp embeddings, OpenAI, legacy, normalization, alias, tokenization, shared cache',g.args.output_space)

async def verify(g,client):
    r=g.router
    rows=corpus('short')
    texts=Path('pairs.txt').read_text(encoding='utf8').splitlines()
    result=await client.vectors(texts)
    require(len(result)==16,'short output count')
    vectors=[struct.unpack('<1024f',v) for v in result]
    scores=measure(reference(g,'short'),vectors,True)
    require(passes(scores),'reference mismatch')
    print('Short quality',json.dumps(scores))
    require(await client.vectors([rows[2],rows[0],rows[2]])==[result[2],result[0],result[2]],'cache order')
    f=await client.call(data=dict(input=texts[0]))
    require(struct.pack('<1024f',*f['data'][0]['embedding'])==result[0],'float serialization')
    require(r.stats['computed_items']==16 and r.stats['cache_hits']==3,'cached request recomputed')
    await llama_checks(g,client,texts,rows,result)
    # All callers share the same in-flight work.
    n=r.stats['computed_items']
    answers=await asyncio.gather(*(client.vectors('并发去重测试') for _ in range(16)))
    require(len(set(x[0] for x in answers))==1 and r.stats['computed_items']==n+1,'coalescing')
    require(r.stats['joined']>0,'no coalesced items')
    # Expiry and distinct data from independent requests.
    r.cache.ttl=.01
    await client.vectors('过期测试')
    await asyncio.sleep(.03)
    await client.vectors('过期测试')
    require(r.cache.expired>=1,'TTL')
    r.cache.ttl=300
    many=[f'跨请求合批测试第{i}组。' for i in range(min(128,4*sum(w.plan['workers'] for w in r.engines)))]
    packed=await asyncio.gather(*(client.vectors(x) for x in many))
    require(r.stats['cross_request_batches']>0,'no cross-request batch')
    require(await client.vectors(many)==[z[0] for z in packed],'reordered elements')
    for data in [dict(input=[]),dict(input=[0,10]),dict(input='x',dimensions=768),dict(input=['[PAD]'])]:
        await client.call(data=data,expect=400)
    limit=g.args.max_pending
    g.args.max_pending=1
    await client.call(data=dict(input=['过载A','过载B']),expect=429)
    g.args.max_pending=limit
    # Bypass cache and force one item per frame, using the exact same input IDs.
    r.cache=Cache(0,0)
    group_size=g.args.max_batch
    g.args.max_batch=1
    require(await client.vectors(rows)==result,'packed vs isolated numerical mismatch')
    g.args.max_batch=group_size
    # A worker we created for this private test exits during one 512-token job.
    # The item must be replayed exactly once and the replacement must become ready.
    w=r.engines[0]
    r.cursor=0
    full=corpus('full')[0]
    task=asyncio.create_task(client.vectors(full))
    for _ in range(500):
        if w.active:break
        await asyncio.sleep(.002)
    require(w.active,'worker never received test item')
    w.process.kill()
    reply=await asyncio.wait_for(task,90)
    require(reply==await client.vectors(full),'replayed output changed')
    for _ in range(500):
        if w.online:break
        await asyncio.sleep(.05)
    require(w.online and r.stats['retried_items']==1,'recovery failed')
    metrics=await client.call('/metrics')
    require(metrics['all_ready'] and metrics['unique_outstanding']==0,'unfinished requests')
    print('PASS topology, LRU, TTL, cache, single-flight, packing, order, validation, overload, recovery')
    print(json.dumps(metrics))

async def benchmark(g,client):
    # Never reuse cached vectors in this test. Vary the call shape, not the data.
    r=g.router
    require(not r.cache.limit,'benchmark cache must be disabled')
    sizes=sum(w.plan['workers'] for w in r.engines)
    concurrency=min(128,max(16,2*sizes))
    short=[f'第{i}项，' + s for i,s in enumerate(Path('pairs.txt').read_text(encoding='utf8').splitlines()*8)]
    full=corpus('full')
    await client.vectors(short[:min(16,len(short))])
    await client.vectors(full[:min(sizes,24)])
    summary={}
    for label,rows in [('short_text',short),('full_512',full)]:
        records=[]
        reference=None
        for mode in ('array','concurrent','concurrent','array','array','concurrent'):
            sem=asyncio.Semaphore(concurrency)
            async def single(x):
                async with sem:return (await client.vectors(x))[0]
            count=r.stats['computed_items']
            cross=r.stats['cross_request_batches']
            batches=r.stats['batches_sent']
            t=time.perf_counter()
            got=(await client.vectors(rows) if mode=='array'
                 else await asyncio.gather(*(single(x) for x in rows)))
            elapsed=time.perf_counter()-t
            require(r.stats['computed_items']==count+len(rows),'expected unique cache-free inputs')
            if reference is None:reference=got
            require(reference==got,'HTTP call modes produced different vectors')
            report=dict(dataset=label,mode=mode,seconds=elapsed,items=len(rows),
                        items_s=len(rows)/elapsed,requests=1 if mode=='array' else len(rows),
                        concurrency=1 if mode=='array' else min(concurrency,len(rows)),
                        batches=r.stats['batches_sent']-batches,cross_batches=r.stats['cross_request_batches']-cross)
            records.append(report)
            print(json.dumps(report),flush=True)
        values={m:statistics.median(x['items_s'] for x in records if x['mode']==m)
                for m in ('array','concurrent')}
        summary[label]=dict(**values,ratio=values['concurrent']/values['array'])
        if label=='full_512':
            scores=measure(read('full.mean.fp32' if g.args.output_space=='gguf-mean' else 'full.fp32'),
                           [struct.unpack('<1024f',v) for v in reference])
            require(passes(scores),'full-length quality regression')
            print('Full quality',json.dumps(scores))
    # Separate cache pass, excluded from the throughput comparison.
    r.cache=Cache(16*1048576,300)
    warm=await client.vectors(full)
    require(warm==reference,'cache population mismatch')
    count=r.stats['computed_items']
    hit_times=[]
    for _ in range(5):
        t=time.perf_counter()
        reply=await client.vectors(full)
        hit_times.append((time.perf_counter()-t)*1000)
        require(reply==warm and r.stats['computed_items']==count,'cached output changed')
    print('Cached 24-item array, median ms',statistics.median(hit_times))
    print('Summary',json.dumps(summary))
    print('Metrics',json.dumps(await client.call('/metrics')))

async def main():
    check_discovery()
    mode=sys.argv[1]
    args=options(sys.argv[2:])
    args.host,args.port='127.0.0.1',0
    if mode=='api-bench':
        args.cache_mib=args.token_cache_mib=0
    else:
        args.cache_mib,args.cache_ttl=16,300
        args.batch_ms=max(args.batch_ms,10)
        args.max_batch=16
    gate=Gateway(args,plans(args))
    try:
        await gate.start()
        client=Client(gate.server.sockets[0].getsockname()[1])
        if mode=='api-bench':await benchmark(gate,client)
        else:await verify(gate,client)
    finally:await gate.stop()

if __name__=='__main__':asyncio.run(main())
