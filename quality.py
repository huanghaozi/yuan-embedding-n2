"""Offline checks for little-endian raw FP32, 1024 floats per request."""
import array, math, sys, json
from pathlib import Path

def read(path):
    a=array.array('f')
    a.frombytes(Path(path).read_bytes())
    if sys.byteorder!='little':
        a.byteswap()
    if not a or len(a)%1024:
        raise ValueError(f'{path} is not N x 1024')
    return [a[i:i+1024] for i in range(0,len(a),1024)]

def dot(x,y):
    return sum(a*b for a,b in zip(x,y))

def measure(ref,actual,paired=False):
    if len(ref)!=len(actual) or (paired and len(ref)!=16):
        raise ValueError('wrong vector count')
    for x in ref+actual:
        if not abs(dot(x,x)-1)<1e-4:
            raise ValueError('invalid or unnormalized vector')
    cos=[dot(a,b)/math.sqrt(dot(a,a)*dot(b,b)) for a,b in zip(ref,actual)]
    errors=[abs(dot(x,y)-dot(a,b)) for i,(x,a) in enumerate(zip(ref,actual))
            for y,b in zip(ref[:i],actual[:i])]
    out=dict(n=len(ref),min_cosine=min(cos),mean_cosine=sum(cos)/len(cos),
             max_pair_error=max(errors,default=0),mean_pair_error=sum(errors)/max(len(errors),1))
    if paired:
        def hits(rows):
            return [i for i,x in enumerate(rows[:8]) if max(range(8),key=lambda j:dot(x,rows[j+8]))==i]
        out.update(ref_hits=hits(ref),hits=hits(actual))
    return out

def passes(metrics):
    return (metrics['min_cosine']>=.995 and metrics['max_pair_error']<=.02
            and set(metrics.get('ref_hits',[]))<=set(metrics.get('hits',[])))

if __name__=='__main__':
    metrics=measure(read(sys.argv[1]),read(sys.argv[2]),'--pairs' in sys.argv)
    print(json.dumps(metrics))
    sys.exit(0 if passes(metrics) else 1)
