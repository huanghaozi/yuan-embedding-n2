"""Text embedding conventions shared by llama-server and the OpenAI endpoint."""
import base64
import json
import math
import struct
from scheduler import Reject

MODEL='Yuan-embedding-2.0-zh'
FLOATS=struct.Struct('<1024f')
ROUTES=('/embedding','/embeddings','/v1/embeddings')

def json_bytes(obj):
    return json.dumps(obj,separators=(',',':'),allow_nan=False).encode()

def text_content(obj):
    # llama-server accepts both a plain string and text-only OpenAI parts.
    if not isinstance(obj,dict):return obj
    content=obj.get('content')
    if isinstance(content,str):return content
    if not isinstance(content,list) or not content or not all(
            isinstance(p,dict) and p.get('type')=='text' and isinstance(p.get('text'),str)
            for p in content):
        raise Reject(400,'Only text content is supported')
    return ''.join(p['text'] for p in content)

def parse(body,path,args):
    if not isinstance(body,dict):raise Reject(400,'Expected a JSON object')
    fmt=body.get('encoding_format','float')
    if fmt not in ('float','base64'):raise Reject(400,'encoding_format must be float or base64')
    if body.get('dimensions',1024)!=1024:raise Reject(400,'Only 1024 dimensions supported')
    # Single-model llama-server echoes the client name, including old GGUF aliases.
    model=body.get('model',args.alias)
    if not isinstance(model,str):raise Reject(400,'model must be a string')
    norm=body.get('embd_normalize',2)
    if type(norm) is not int or not -1<=norm<=2147483647:
        raise Reject(400,'embd_normalize must be an integer >= -1')
    field='input' if 'input' in body else 'content'
    if field not in body:raise Reject(400,'Provide input or content')
    items=body[field]
    if isinstance(items,(str,dict)) or (isinstance(items,list) and items and type(items[0]) is int):
        items=[items]
    if not isinstance(items,list) or not items:raise Reject(400,field+' must be nonempty')
    if len(items)>args.max_items:raise Reject(413,'Too many input items')
    style='oai' if path=='/v1/embeddings' and field=='input' else 'native'
    if path=='/embedding' and args.legacy_embedding:
        if len(items)!=1:raise Reject(400,'Legacy /embedding requires a single input')
        style='legacy'
    return items,style,fmt,model,norm

def vector(value,norm):
    floats=FLOATS.unpack(value)
    # Native workers already emit the actual raw projection (-1) or L2 (2).
    if norm in (-1,2):return floats
    peak=max(map(abs,floats))
    if not peak:return floats
    if norm==0:
        scale=32760.0/peak
    elif norm==1:
        scale=1.0/sum(map(abs,floats))
    else:
        scale=1.0/(peak*sum((abs(x)/peak)**norm for x in floats)**(1.0/norm))
    # Round back to float32 so JSON and base64 describe identical vectors.
    return FLOATS.unpack(FLOATS.pack(*(x*scale for x in floats)))

def response_item(i,value,style,fmt,norm):
    if style=='oai' and fmt=='base64':
        if norm not in (-1,2):value=FLOATS.pack(*vector(value,norm))
        return json_bytes(dict(object='embedding',index=i,embedding=base64.b64encode(value).decode(),
                               encoding_format='base64'))
    v=vector(value,norm)
    if style=='native':return json_bytes(dict(index=i,embedding=[v]))
    if style=='legacy':return json_bytes(dict(embedding=v))
    return json_bytes(dict(object='embedding',index=i,embedding=v))

def response(chunks,style,model,tokens):
    if style=='legacy':return chunks[0]
    data=b'['+b','.join(chunks)+b']'
    if style=='native':return data
    prefix=json_bytes(dict(object='list',model=model,usage=dict(prompt_tokens=tokens,total_tokens=tokens)))
    return prefix[:-1]+b',"data":'+data+b'}'

def models(alias):
    entry=dict(id=alias,object='model',owned_by='IEITYuan',created=0,
               meta=dict(n_ctx_train=512,n_embd=1024,n_vocab=21128))
    info=dict(name=alias,model=alias,type='model',capabilities=['embedding'],
              details=dict(format='yuan.q8',family='bert',quantization_level='Q8'))
    return dict(object='list',data=[entry],models=[info])

def tokenize(body,tok):
    if not isinstance(body,dict) or not isinstance(body.get('content'),str):
        raise Reject(400,'Expected text in content')
    if len(body['content'])>65536:raise Reject(413,'Text exceeds 65536 characters')
    ids=tok.tokenize(body['content'],parse_special=body.get('parse_special',True))
    if body.get('add_special',False):ids=[101]+ids+[102]
    if body.get('with_pieces',False):
        pieces={v:k for k,v in tok.vocab.items()}
        ids=[dict(id=n,piece=pieces[n]) for n in ids]
    return dict(tokens=ids)

def error(status,message):
    kind={404:'not_found_error',429:'rate_limit_error',503:'unavailable_error'}
    return json_bytes({'error':dict(code=status,message=message,
                      type=kind.get(status,'invalid_request_error' if status<500 else 'server_error'))})
