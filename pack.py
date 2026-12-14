"""Yuan 24x1024 -> prepacked signed INT8 panels. Run in this directory."""
import argparse, json, os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from safetensors import safe_open
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('model',type=Path)
p.add_argument('--out',default='yuan.q8')
args=p.parse_args()
root=args.model
cfg=json.loads((root/'config.json').read_text(encoding='utf8'))
assert [cfg[k] for k in ('hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','max_position_embeddings','vocab_size','hidden_act')]==[1024,4096,24,16,512,21128,'gelu']
stats=np.load('stats.npz')
f=open(args.out+'.part','wb')
f.write(b'YUAN8N24'+bytes(56))
def put(x):
    np.ascontiguousarray(x,dtype='<f4').tofile(f)
def rows(w):
    scale=np.maximum(np.max(np.abs(w),axis=1),1e-10)/127
    return scale, np.rint(w/scale[:,None]).clip(-127,127).astype('i1')

def dense(w,b,stat,corrections=None):
    # x W^T = (x / s) (W*s)^T. Correct average rounding drift at calibration mean.
    mean,sd,peak=stat
    wa=np.maximum(np.abs(w).max(0),1e-6)
    a=np.minimum(peak,abs(mean)+5*sd)
    s=(np.maximum(a,0.05)/wa)**0.5
    s=np.clip(s/np.median(s),0.25,4.0)
    iw=1/s
    sw,q=rows(w*s)
    residual=w-q.astype('f4')*sw[:,None]*iw
    b=b+residual@mean
    put(iw); put(sw); put(b)
    n,k=w.shape
    # [out8, inner8, out_pair, row_of_pair, byte]
    q.reshape(n//8,8,k//8,8).transpose(0,2,1,3).copy().tofile(f)
    if corrections:
        for keep in corrections:
            put((q[:,keep:].astype('f4')@(iw[keep:]*mean[keep:]))*sw)
def norm(key):
    put(t(key+'.weight')); put(t(key+'.bias'))
with safe_open(str(root/'model.safetensors'),framework='numpy') as sf:
    t=sf.get_tensor
    sw,q=rows(t('embeddings.word_embeddings.weight'))
    put(sw);q.tofile(f)
    put(t('embeddings.position_embeddings.weight')+t('embeddings.token_type_embeddings.weight')[0])
    norm('embeddings.LayerNorm')
    for i in range(24):
        base=f'encoder.layer.{i}.'
        def wb(name):
            return [t(base+name+'.'+suffix) for suffix in ('weight','bias')]
        def st(key): return stats[str(i)+key]
        qkv=[wb('attention.self.'+kind) for kind in ('query','key','value')]
        # q dot b_key is constant across keys and cancels under softmax.
        qkv[1][1]=np.zeros_like(qkv[1][1])
        dense(*[np.concatenate(v) for v in zip(*qkv)],st('qkv'))
        dense(*wb('attention.output.dense'),st('att'))
        norm(base+'attention.output.LayerNorm')
        u,ub=wb('intermediate.dense')
        d,db=wb('output.dense')
        sd=st('down')
        importance=np.linalg.norm(d,axis=0)*sd[1]
        order=np.argsort(-importance,kind='stable')
        dense(u[order],ub[order],st('up'))
        dense(d[:,order],db,sd[:,order],[3840,3584,3072,2560])
        norm(base+'output.LayerNorm')
with safe_open(str(root/'2_Dense/model.safetensors'),framework='numpy') as sf:
    put(sf.get_tensor('linear.weight')[:1024])
    put(sf.get_tensor('linear.bias')[:1024])
f.close()
os.replace(args.out+'.part',args.out)
print(args.out,os.stat(args.out).st_size)
