"""Create a deterministic split, FP32 oracle and activation statistics. Offline."""
import argparse, json, hashlib, shutil
from pathlib import Path
from tokenizers import Tokenizer

def encode(src, dst, tok):
    rows = [tok.encode(x.strip()).ids for x in Path(src).read_text(encoding='utf-8-sig').splitlines()]
    save_ids(dst, rows)
    return rows

def save_ids(dst, rows):
    Path(dst).write_text(''.join(' '.join(map(str,r))+'\n' for r in rows),encoding='ascii')

def prepare(model, corpus, threads):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from transformers import BertModel
    torch.set_num_threads(threads)
    torch.manual_seed(42)
    tok = Tokenizer.from_file(str(model/'tokenizer.json'))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    if (model/'tokenizer.json').resolve()!=Path('tokenizer.json').resolve():
        shutil.copyfile(model/'tokenizer.json','tokenizer.json')
    short = encode('pairs.txt','short.ids',tok)
    parts = {}
    seen = set()
    for line in corpus.read_text(encoding='utf-8').splitlines():
        item = json.loads(line)
        ids = tok.encode(item['prompt'].strip()).ids
        if len(ids)==512 and 0 not in ids and tuple(ids) not in seen:
            parts.setdefault(item['cap'],[]).append(ids)
            seen.add(tuple(ids))
    print('available full-length', {k:len(v) for k,v in parts.items()},flush=True)
    # First eight from each category for testing, a disjoint eight for calibration.
    test = [v[i] for i in range(8) for v in parts.values() if i<len(v)]
    cal = [v[i] for i in range(8,16) for v in parts.values() if i<len(v)]
    assert len(test)>=16 and len(cal)>=16
    save_ids('full.ids',test)
    save_ids('sample.ids',test[:4])
    print('calibration',len(cal),'test',len(test),flush=True)
    net = BertModel.from_pretrained(str(model),local_files_only=True,attn_implementation='sdpa').eval()
    head=load_file(str(model/'2_Dense/model.safetensors'))
    sums={}
    def collect(name):
        def hook(layer,inputs):
            x=inputs[0].flatten(0,1)
            if name not in sums: sums[name]=[0,0,0,0]
            s=sums[name]
            s[0]+=x.shape[0]
            s[1]+=x.sum(0)
            s[2]+=(x*x).sum(0)
            s[3]=torch.maximum(s[3],x.abs().amax(0)) if isinstance(s[3],torch.Tensor) else x.abs().amax(0)
        return hook
    hooks=[]
    for i,layer in enumerate(net.encoder.layer):
        for name,mod in zip(('qkv','att','up','down'),[layer.attention.self.query, layer.attention.output.dense,layer.intermediate.dense,layer.output.dense]):
            hooks.append(mod.register_forward_pre_hook(collect(str(i)+name)))
    @torch.inference_mode()
    def run(rows,stem=None):
        out=[]
        means=[]
        for row in rows:
            t=torch.tensor([row])
            h=net(input_ids=t).last_hidden_state.mean(1)
            if stem:means.append(torch.nn.functional.normalize(h).numpy()[0])
            y=torch.nn.functional.linear(h,head['linear.weight'][:1024],head['linear.bias'][:1024])
            out.append(torch.nn.functional.normalize(y).numpy()[0])
        if stem:np.stack(means).astype('<f4').tofile(stem+'.mean.fp32')
        return np.stack(out)
    run(cal)
    for hook in hooks: hook.remove()
    np.savez('stats.npz', **{k:torch.stack((s/n,(sq/n-(s/n)**2).clamp(min=0).sqrt(),mx)).numpy() for k,(n,s,sq,mx) in sums.items()})
    print('calibration finished',flush=True)
    for name,rows in [('short',short),('full',test)]:
        y=run(rows,name)
        y.astype('<f4').tofile(name+'.fp32')
        print(name,y.shape,'mean norm',np.linalg.norm(y,axis=1).mean(),flush=True)
    for f in ['model.safetensors','2_Dense/model.safetensors','tokenizer.json']:
        with open(model/f,'rb') as stream: print(f,hashlib.file_digest(stream,'sha256').hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path)
    p.add_argument('--corpus',type=Path)
    p.add_argument('--threads',type=int,default=12)
    p.add_argument('--text')
    p.add_argument('--ids',default='input.ids')
    a=p.parse_args()
    if a.text:
        tok=Tokenizer.from_file('tokenizer.json')
        tok.no_padding()
        tok.enable_truncation(max_length=512)
        encode(a.text,a.ids,tok)
    else:
        if not a.model or not a.corpus: p.error('provide --model and --corpus, or --text')
        prepare(a.model,a.corpus,a.threads)
