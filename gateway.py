"""Offline HTTP gateway for one or more resident Yuan NUMA replicas."""
import argparse
import asyncio
import base64
import hashlib
import json
import math
import re
import signal
import struct
import sys
from http import HTTPStatus
from text_ids import WordPiece
from topology import plans
from workdir import workdir
from scheduler import Cache,Reject,Router

MODEL='Yuan-embedding-2.0-zh'
FLOATS=struct.Struct('<1024f')

def options(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nodes',default='auto',help='auto or list/ranges such as 0,2-3')
    p.add_argument('--local-shards',type=int,default=0,help='test only, split affinity without NUMA')
    p.add_argument('--workers',type=int,default=0,help='groups per NUMA replica, 0=auto')
    p.add_argument('--threads',type=int,default=0,help='threads in each group, 0=auto')
    p.add_argument('--pv',type=int,choices=(8,15,16),help='force common attention precision')
    p.add_argument('--no-tuning',action='store_true',help='ignore best-nodeN.json')
    p.add_argument('--inspect',action='store_true',help='print topology and exit without loading')
    p.add_argument('--host',default='127.0.0.1')
    p.add_argument('--port',type=int,default=8080)
    p.add_argument('--batch-ms',type=float,default=2)
    p.add_argument('--max-batch',type=int,default=16)
    p.add_argument('--cache-mib',type=int,default=128)
    p.add_argument('--token-cache-mib',type=int,default=8)
    p.add_argument('--cache-ttl',type=float,default=3600)
    p.add_argument('--max-items',type=int,default=256)
    p.add_argument('--max-pending',type=int,default=4096)
    p.add_argument('--max-body',type=int,default=2097152)
    p.add_argument('--clients',type=int,default=256)
    p.add_argument('--timeout',type=float,default=180)
    p.add_argument('--engine-timeout',type=float,default=60)
    a=p.parse_args(argv)
    if not (0<=a.port<=65535 and 1<=a.max_batch<=64 and 0<=a.batch_ms<=1000
            and min(a.cache_mib,a.token_cache_mib,a.cache_ttl,a.threads,a.workers,a.local_shards)>=0
            and 1<=a.max_items<=4096 and min(a.max_pending,a.max_body,a.clients)>0
            and 0<a.timeout<86400 and 0<a.engine_timeout<86400 and math.isfinite(a.cache_ttl)):
        p.error('Invalid resource or time limit')
    return a

def json_bytes(obj):
    return json.dumps(obj,separators=(',',':'),allow_nan=False).encode()

class Gateway:
    def __init__(self,args,configs):
        self.args=args
        self.router=Router(args,configs)
        self.tok=WordPiece()
        self.tokens=Cache(args.token_cache_mib*1048576,args.cache_ttl)
        self.clients=set()
        self.server=None

    def key(self,x):
        if isinstance(x,str):
            if len(x)>65536:raise Reject(413,'Text exceeds 65536 characters')
            digest=hashlib.sha256(x.encode()).digest() if self.tokens.limit else None
            old=self.tokens.get(digest) if digest is not None else None
            if old is not None:
                self.router.stats['token_cache_hits']+=1
                return old
            ids=self.tok.encode(x)
        elif isinstance(x,list):
            digest=None
            ids=x
            if (not 2<=len(ids)<=512 or ids[0]!=101 or ids[-1]!=102 or
                any(type(i) is not int or not 1<=i<21128 for i in ids)):
                raise Reject(400,'Expected 2..512 non-padding Yuan IDs, including 101 and 102')
        else:raise Reject(400,'Expected strings or arrays of token IDs')
        packed=struct.pack('<'+str(len(ids)+1)+'H',len(ids),*ids)
        if digest is not None:self.tokens.save(digest,packed)
        return packed

    async def embed(self,body):
        if not isinstance(body,dict):raise Reject(400,'Expected a JSON object')
        fmt=body.get('encoding_format','float')
        if fmt not in ('float','base64'):raise Reject(400,'encoding_format must be float or base64')
        if body.get('dimensions',1024)!=1024:raise Reject(400,'Only 1024 dimensions supported')
        if body.get('model',MODEL) not in (MODEL,'IEITYuan/'+MODEL):
            raise Reject(400,'Expected model '+MODEL)
        x=body.get('input')
        if isinstance(x,str) or (isinstance(x,list) and x and type(x[0]) is int):x=[x]
        if not isinstance(x,list) or not x:raise Reject(400,'input must be nonempty')
        if len(x)>self.args.max_items:raise Reject(413,'Too many input items')
        keys=[]
        for i,item in enumerate(x):
            if i and i%8==0:await asyncio.sleep(0)
            keys.append(self.key(item))
        values=await self.router.submit(keys)
        tokens=sum(len(k)//2-1 for k in keys)
        chunks=[]
        for i,v in enumerate(values):
            if i and i%8==0:await asyncio.sleep(0)
            emb=base64.b64encode(v).decode() if fmt=='base64' else FLOATS.unpack(v)
            chunks.append(json_bytes(dict(object='embedding',index=i,embedding=emb)))
        prefix=json_bytes(dict(object='list',model=MODEL,usage=dict(prompt_tokens=tokens,total_tokens=tokens)))
        return prefix[:-1]+b',"data":['+b','.join(chunks)+b']}'

    async def dispatch(self,method,path,body):
        if method=='GET':
            if path=='/health':
                health=self.router.health()
                return (200 if health['ready'] else 503),json_bytes(health)
            if path=='/metrics':
                stats=self.router.metrics()
                stats.update(token_cache=self.tokens.stats(),connections=len(self.clients))
                return 200,json_bytes(stats)
            if path=='/v1/models':
                return 200,json_bytes(dict(object='list',data=[dict(id=MODEL,object='model',owned_by='IEITYuan')]))
        if method=='POST' and path=='/v1/embeddings':
            return 200,await self.embed(json.loads(body.decode('utf-8')))
        raise Reject(404,'Unknown endpoint')

    async def request(self,reader,writer):
        try:raw=await asyncio.wait_for(reader.readuntil(b'\r\n\r\n'),30)
        except asyncio.LimitOverrunError:raise Reject(431,'Headers too large')
        lines=raw[:-4].split(b'\r\n')
        method,path,version=lines[0].decode('ascii').split()
        if version not in ('HTTP/1.1','HTTP/1.0'):raise Reject(400,'Expected HTTP/1.x')
        headers={}
        for line in lines[1:]:
            k,sep,v=line.partition(b':')
            if not sep or k!=k.strip() or not k:raise Reject(400,'Malformed headers')
            k=k.lower()
            if k in headers and k in (b'content-length',b'transfer-encoding'):
                raise Reject(400,'Duplicate framing header')
            headers[k]=v.strip().lower()
        if b'transfer-encoding' in headers:raise Reject(400,'Use Content-Length')
        if method=='POST' and b'content-length' not in headers:raise Reject(411,'Use Content-Length')
        length=headers.get(b'content-length',b'0')
        if not re.fullmatch(b'[0-9]{1,10}',length):raise Reject(400,'Invalid Content-Length')
        length=int(length)
        if length>self.args.max_body:raise Reject(413,'Body too large')
        if headers.get(b'expect')==b'100-continue':writer.write(b'HTTP/1.1 100 Continue\r\n\r\n')
        body=await asyncio.wait_for(reader.readexactly(length),30)
        status,data=await self.dispatch(method,path.partition('?')[0],body)
        return status,data,version=='HTTP/1.1' and b'close' not in headers.get(b'connection',b'')

    async def client(self,reader,writer):
        task=asyncio.current_task()
        busy=len(self.clients)>=self.args.clients
        self.clients.add(task)
        try:
            for _ in range(1000):
                keep=False
                try:
                    if busy:raise Reject(503,'Connection limit reached')
                    code,data,keep=await self.request(reader,writer)
                except Reject as exc:code,data=exc.status,json_bytes({'error':{'message':str(exc)}})
                except (UnicodeError,ValueError,RecursionError,struct.error):
                    code,data=400,json_bytes({'error':{'message':'Invalid request data'}})
                except (asyncio.IncompleteReadError,asyncio.TimeoutError,ConnectionError):break
                except Exception as exc:
                    print('Request failed',type(exc).__name__,file=sys.stderr,flush=True)
                    code,data=500,json_bytes({'error':{'message':'Internal error'}})
                keep=keep and _<999
                connection='keep-alive' if keep else 'close'
                header=(f'HTTP/1.1 {code} {HTTPStatus(code).phrase}\r\nContent-Type: application/json\r\n'
                        f'Content-Length: {len(data)}\r\nConnection: {connection}\r\n'
                        'Cache-Control: no-store\r\n\r\n').encode()
                writer.write(header+data)
                await asyncio.wait_for(writer.drain(),30)
                if not keep:break
        except (asyncio.TimeoutError,ConnectionError):pass
        finally:
            self.clients.discard(task)
            writer.close()

    async def start(self):
        await self.router.start()
        self.server=await asyncio.start_server(self.client,self.args.host,self.args.port,
                                               limit=32768,backlog=self.args.clients)
        print('Ready',self.server.sockets[0].getsockname(),'instances',len(self.router.engines),flush=True)

    async def stop(self):
        if self.server:
            self.server.close()
            await self.server.wait_closed()
        clients=list(self.clients)
        for task in clients:task.cancel()
        await asyncio.gather(*clients,return_exceptions=True)
        await self.router.stop()

async def main(a):
    workdir()
    config=plans(a)
    if a.inspect:
        print(json.dumps(config,indent=2))
        return
    gate=Gateway(a,config)
    stop=asyncio.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig,stop.set)
    try:
        await gate.start()
        await stop.wait()
    finally:await gate.stop()

if __name__=='__main__':
    try:asyncio.run(main(options()))
    except (OSError,ValueError,RuntimeError) as e:sys.exit(str(e))
