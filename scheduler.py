"""Shared single-event-loop admission, work distribution and resident ARM workers."""
import asyncio
import json
import struct
import sys
import time
from collections import OrderedDict,Counter,deque
from dataclasses import dataclass
from topology import placement

clock=time.monotonic
HEADER=struct.Struct('<II')
VECTOR=4096

class Reject(Exception):
    def __init__(self,status,message):
        super().__init__(message)
        self.status=status

class Cache:
    def __init__(self,limit,ttl):
        self.limit,self.ttl=limit,ttl
        self.items=OrderedDict()
        self.used=self.evicted=self.expired=0
    def get(self,key):
        record=self.items.get(key)
        if record is None:return None
        expiry,value,cost=record
        if expiry<=clock():
            del self.items[key]
            self.used-=cost
            self.expired+=1
            return None
        self.items.move_to_end(key)
        return value
    def save(self,key,value):
        cost=len(key)+len(value)+320
        if not self.ttl or cost>self.limit:return
        if key in self.items:self.used-=self.items.pop(key)[2]
        while self.used+cost>self.limit:
            self.used-=self.items.popitem(last=False)[1][2]
            self.evicted+=1
        self.items[key]=(clock()+self.ttl,value,cost)
        self.used+=cost
    def stats(self):
        return dict(entries=len(self.items),charged_bytes=self.used,limit_bytes=self.limit,
                    evictions=self.evicted,expired=self.expired,ttl_s=self.ttl)

@dataclass
class Item:
    key:bytes
    future:asyncio.Future
    arrived:float
    source:int
    refs:int=0
    attempts:int=0
    @property
    def size(self):
        return ((len(self.key)//2-1)+7)//8*8

class Worker:
    def __init__(self,router,plan):
        self.router,self.plan=router,plan
        self.online=False
        self.process=self.task=None
        self.details={}
        self.active={}
        self.stats=Counter()
        self.load=0
        self.latency=None
        self.last_error=None

    async def start(self):
        p=self.plan
        cmd=['./'+p['binary'],'--stream','--cpus',','.join(map(str,p['cpus'])),
             '--output-space',self.router.args.output_space]
        for k in ('workers','threads','pv','block','kc','node'):
            if k=='node' and p[k]<0:continue
            cmd.extend(('--'+k,str(p[k])))
        self.process=await asyncio.create_subprocess_exec(*cmd,stdin=asyncio.subprocess.PIPE,
                                                         stdout=asyncio.subprocess.PIPE)
        line=await asyncio.wait_for(self.process.stdout.readline(),90)
        expected=['YQN2',*map(str,[p['node'],p['workers'],p['threads'],*p['cpus']])]
        if line.decode().split()!=expected:
            raise RuntimeError(f"Engine failed to bind or load on instance {p['index']}")
        self.details=placement(self.process.pid,p)
        self.online=True
        self.router.kick()
        print(json.dumps(self.snapshot()),file=sys.stderr,flush=True)

    def snapshot(self):
        return dict(**self.plan,**self.details,online=self.online,
                    pid=self.process.pid if self.process else None,busy=len(self.active),
                    active_padded_tokens=self.load,metrics=dict(self.stats),
                    last_failure=self.last_error,ewma_batch_ms=self.latency)

    def send(self,items):
        r=self.router
        r.next_id=(r.next_id+1)&0xffffffff
        seq=r.next_id
        n=sum(it.size for it in items)
        for it in items:it.attempts+=1
        watchdog=asyncio.get_running_loop().call_later(r.args.engine_timeout,self.timeout,seq)
        self.active[seq]=(items,clock(),n,watchdog)
        self.load+=n
        if len({it.source for it in items})>1:r.stats['cross_request_batches']+=1
        r.stats['batches_sent']+=1
        r.hist[len(items)]+=1
        # At most one compact frame (~1 KiB) per worker group is outstanding.
        try:self.process.stdin.write(HEADER.pack(seq,len(items))+b''.join(i.key for i in items))
        except (OSError,RuntimeError):self.timeout(seq)

    def timeout(self,seq):
        if seq in self.active and self.process and self.process.returncode is None:
            self.stats['engine_timeouts']+=1
            self.online=False
            try:self.process.kill()
            except ProcessLookupError:pass

    async def receive(self):
        stream=self.process.stdout
        while True:
            seq,count=HEADER.unpack(await stream.readexactly(8))
            if seq not in self.active or count!=len(self.active[seq][0]):
                raise RuntimeError('Engine response mismatch')
            buf=await stream.readexactly(count*VECTOR)
            items,start,n,timer=self.active.pop(seq)
            timer.cancel()
            elapsed=(clock()-start)*1000
            self.latency=elapsed if self.latency is None else .85*self.latency+.15*elapsed
            self.load-=n
            self.stats.update(items=count,batches=1,padded_tokens=n)
            for i,item in enumerate(items):
                self.router.finish(item,buf[i*VECTOR:(i+1)*VECTOR])
            self.router.kick()

    async def close(self):
        self.online=False
        proc=self.process
        if not proc:return
        if proc.stdin:proc.stdin.close()
        if proc.returncode is None:
            try:proc.terminate()
            except ProcessLookupError:pass
        try:await asyncio.wait_for(proc.wait(),3)
        except asyncio.TimeoutError:
            try:proc.kill()
            except ProcessLookupError:pass
            await proc.wait()
        self.process=None

    async def supervise(self):
        delay=.25
        while True:
            try:
                if not self.online:await self.start()
                await self.receive()
            except Exception as e:
                self.online=False
                self.last_error=str(e)
                self.stats['failures']+=1
                print('Engine offline',self.plan['index'],str(e),file=sys.stderr,flush=True)
                for items,_,_,timer in self.active.values():
                    timer.cancel()
                    self.router.recover(items)
                self.active.clear()
                self.load=0
                await self.close()
                await asyncio.sleep(delay)
                delay=min(5,delay*2)
                self.stats['restarts']+=1

class Router:
    def __init__(self,args,plans):
        self.args=args
        self.cache=Cache(args.cache_mib*1048576,args.cache_ttl)
        self.engines=[Worker(self,p) for p in plans]
        self.by_key={}
        self.waiting=deque()
        self.stats,self.hist=Counter(),Counter()
        self.next_id=self.source=self.cursor=0
        self.queued=self.queued_tokens=self.full=0
        self.wakeup=self.timer=None
        self.closed=False

    async def start(self):
        results=await asyncio.gather(*(w.start() for w in self.engines),return_exceptions=True)
        for result in results:
            if isinstance(result,BaseException):
                await self.stop()
                raise result
        for w in self.engines:w.task=asyncio.create_task(w.supervise())

    async def stop(self):
        self.closed=True
        if self.timer:self.timer.cancel()
        if self.wakeup:self.wakeup.cancel()
        tasks=[w.task for w in self.engines if w.task]
        for t in tasks:t.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        for w in self.engines:
            for *_,timer in w.active.values():timer.cancel()
        await asyncio.gather(*(w.close() for w in self.engines))
        for it in self.by_key.values():
            if not it.future.done():it.future.set_result(None)

    def health(self):
        return dict(output_space=self.args.output_space,model=self.args.alias,
                    ready=any(w.online for w in self.engines),
                    all_ready=all(w.online for w in self.engines),
                    engines=[w.snapshot() for w in self.engines])
    def metrics(self):
        return dict(**self.health(),queue_items=self.queued,queue_padded_tokens=self.queued_tokens,
                    unique_outstanding=len(self.by_key),counters=dict(self.stats),
                    batch_sizes=dict(self.hist),cache=self.cache.stats())

    def kick(self):
        if self.closed or self.wakeup:return
        self.wakeup=asyncio.get_running_loop().call_soon(self.pump)

    def enqueue(self,items):
        if not items:return
        self.waiting.append(deque(items))
        self.queued+=len(items)
        self.queued_tokens+=sum(i.size for i in items)
        self.full+=sum(i.size==512 for i in items)
        self.kick()

    def recover(self,items):
        retry=[]
        for it in items:
            if it.attempts<2 and it.refs:
                retry.append(it)
                self.stats['retried_items']+=1
            else:self.finish(it,None)
        self.enqueue(retry)
        self.kick()

    def finish(self,it,vector):
        self.by_key.pop(it.key,None)
        if vector is not None:
            self.cache.save(it.key,vector)
            self.stats['computed_items']+=1
        else:self.stats['failed_or_abandoned']+=1
        it.future.set_result(vector)

    async def submit(self,keys):
        # No await before admission commits. A rejected request queues nothing.
        unique=list(dict.fromkeys(keys))
        refs={}
        new=[]
        cached=0
        self.source+=1
        now=clock()
        loop=asyncio.get_running_loop()
        for k in unique:
            v=self.cache.get(k)
            if v is not None:
                cached+=1
            elif k in self.by_key:v=self.by_key[k]
            else:
                v=Item(k,loop.create_future(),now,self.source)
                new.append(v)
            refs[k]=v
        if len(self.by_key)+len(new)>self.args.max_pending:
            self.stats['overload']+=1
            raise Reject(429,'Inference queue full')
        if new and not any(w.online for w in self.engines):raise Reject(503,'No ready engine')
        inflight=[v for v in refs.values() if isinstance(v,Item)]
        for it in inflight:it.refs+=1
        for it in new:self.by_key[it.key]=it
        self.enqueue(new)
        self.stats.update(requests=1,inputs=len(keys),new_items=len(new),cache_hits=cached,
                          joined=len(inflight)-len(new),within_request_duplicates=len(keys)-len(unique))
        try:
            if inflight:
                _,left=await asyncio.wait([it.future for it in inflight],timeout=self.args.timeout)
                if left:
                    self.stats['request_timeouts']+=1
                    raise Reject(504,'Embedding timeout')
                for it in inflight:
                    value=it.future.result()
                    if value is None:raise Reject(503,'Inference failed')
                    refs[it.key]=value
            return [refs[k] for k in keys]
        finally:
            for it in inflight:it.refs-=1

    def take(self):
        # One item per request per turn keeps a large array from owning the queue.
        q=self.waiting.popleft()
        it=q.popleft()
        if q:self.waiting.append(q)
        self.queued-=1
        self.queued_tokens-=it.size
        self.full-=int(it.size==512)
        return it

    def pump(self):
        self.wakeup=None
        if self.closed or not self.waiting:return
        if self.timer:self.timer.cancel();self.timer=None
        # Make a wave of idle lanes. Prefer the least loaded node, rotate ties.
        slots=[]
        count=len(self.engines)
        for i,w in enumerate(self.engines):
            if not w.online:continue
            cap=w.plan['workers']
            for j in range(cap-len(w.active)):
                slots.append(((len(w.active)+j)/cap,w.load/cap,(i-self.cursor)%count,i))
        if not slots:return
        slots.sort()
        # A full panel never waits for other requests. Small ones get a bounded
        # collection window measured from admission, not from each new arrival.
        deadline=min(q[0].arrived for q in self.waiting)+self.args.batch_ms/1000
        if (not self.full and self.queued_tokens<512*len(slots)
            and self.queued<self.args.max_batch*len(slots) and deadline>clock()):
            self.timer=asyncio.get_running_loop().call_at(deadline,self.kick)
            return
        packs=[[] for _ in slots]
        used=[0]*len(slots)
        while self.waiting:
            it=self.waiting[0][0]
            if not it.refs:
                self.finish(self.take(),None)
                continue
            size=it.size
            best=min((i for i,x in enumerate(used) if x+size<=512 and
                      len(packs[i])<self.args.max_batch),key=used.__getitem__,default=None)
            if best is None:break
            packs[best].append(self.take())
            used[best]+=size
        for slot,items in zip(slots,packs):
            if items:
                i=slot[-1]
                self.engines[i].send(items)
                self.cursor=(i+1)%count
