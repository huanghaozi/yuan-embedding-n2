"""Offline HTTP gateway for one or more resident Yuan NUMA replicas."""
import argparse
import asyncio
import llama_api as llama
import hashlib
import json
import math
import re
import signal
import os
import socket
import struct
import sys
from http import HTTPStatus
from text_ids import WordPiece
from topology import plans
from workdir import workdir
from scheduler import Cache,Reject,Router

MODEL=llama.MODEL
json_bytes=llama.json_bytes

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
    p.add_argument('-a','--alias',default=MODEL,help='model name advertised to llama.cpp clients')
    p.add_argument('--output-space',choices=('projected','gguf-mean'),default='gguf-mean',
                   help='projected: official Dense prefix; gguf-mean: unprojected BERT mean')
    p.add_argument('--legacy-embedding',action='store_true',
                   help='return a flat single embedding object for old /embedding clients')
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
            if not 1<=len(x)<=512 or any(type(i) is not int or not 1<=i<21128 for i in x):
                raise Reject(400,'Expected non-padding Yuan token IDs')
            ids=([101] if x[0]!=101 else [])+x+([102] if x[-1]!=102 else [])
            if len(ids)>512:raise Reject(400,'At most 512 tokens including 101 and 102')
        else:raise Reject(400,'Expected strings or arrays of token IDs')
        packed=struct.pack('<'+str(len(ids)+1)+'H',len(ids),*ids)
        if digest is not None:self.tokens.save(digest,packed)
        return packed

    async def embed(self,body,path='/v1/embeddings'):
        items,style,fmt,model,norm=llama.parse(body,path,self.args)
        keys=[]
        for i,item in enumerate(items):
            if i and i%8==0:await asyncio.sleep(0)
            key=self.key(llama.text_content(item))
            # The raw bit is part of the queue and cache key, never the token count.
            if norm==-1:key=key[:1]+bytes([key[1]|128])+key[2:]
            keys.append(key)
        values=await self.router.submit(keys)
        chunks=[]
        for i,value in enumerate(values):
            if i and i%8==0:await asyncio.sleep(0)
            chunks.append(llama.response_item(i,value,style,fmt,norm))
        return llama.response(chunks,style,model,sum(len(k)//2-1 for k in keys))

    async def dispatch(self,method,path,body):
        path=path.rstrip('/')
        if method=='GET':
            if path in ('/health','/v1/health'):
                health=self.router.health()
                health['status']='ok' if health['ready'] else 'unavailable'
                return (200 if health['ready'] else 503),json_bytes(health)
            if path=='/metrics':
                stats=self.router.metrics()
                stats.update(token_cache=self.tokens.stats(),connections=len(self.clients))
                return 200,json_bytes(stats)
            if path in ('/models','/v1/models'):
                return 200,json_bytes(llama.models(self.args.alias))
        if method=='POST':
            if path in llama.ROUTES:return 200,await self.embed(json.loads(body.decode('utf-8')),path)
            if path=='/tokenize':return 200,json_bytes(llama.tokenize(json.loads(body.decode('utf-8')),self.tok))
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
                except Reject as exc:code,data=exc.status,llama.error(exc.status,str(exc))
                except (UnicodeError,ValueError,RecursionError,struct.error):
                    code,data=400,llama.error(400,'Invalid request data')
                except (asyncio.IncompleteReadError,asyncio.TimeoutError,ConnectionError):break
                except Exception as exc:
                    print('Request failed',type(exc).__name__,file=sys.stderr,flush=True)
                    code,data=500,llama.error(500,'Internal error')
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
        # Announce readiness only after all replica bindings and the socket are live.
        address=os.environ.get('NOTIFY_SOCKET')
        if address:
            if address.startswith('@'):address='\0'+address[1:]
            with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as notify:
                notify.sendto(b'READY=1',address)
        await stop.wait()
    finally:await gate.stop()

if __name__=='__main__':
    try:asyncio.run(main(options()))
    except (OSError,ValueError,RuntimeError) as e:sys.exit(str(e))
