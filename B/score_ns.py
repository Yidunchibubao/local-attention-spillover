from simulate_b import np,csv,OUT,curves
from tokenizers import Tokenizer
import torch,math,time,hashlib
from transformers import GPT2LMHeadModel
root=OUT.parent/'gpt2'
assert hashlib.sha256((root/'model.safetensors').read_bytes()).hexdigest()=='248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'
tok=Tokenizer.from_file(str(root/'tokenizer.json'))
def enc(w):return tuple(tok.encode(w,add_special_tokens=False).ids)
empty=enc('<|endoftext|>')
model=GPT2LMHeadModel.from_pretrained(root,local_files_only=True).eval().half().cuda()
@torch.inference_mode()
def score(pairs):
    order=sorted(range(len(pairs)),key=lambda i:sum(map(len,pairs[i])))
    out=np.empty(len(order))
    for start in range(0,len(order),192):
        ix=order[start:start+192]
        batch=[pairs[i] for i in ix]
        width=sum(map(len,batch[-1]))-1
        ids=torch.tensor([(x+y)[:-1]+(0,)*(width+1-len(x+y)) for x,y in batch],device='cuda')
        i,j,t=torch.tensor([(a,len(x)-1+b,v) for a,(x,y) in enumerate(batch) for b,v in enumerate(y)],device='cuda').T
        h=model.transformer(ids,use_cache=False).last_hidden_state
        loss=torch.nn.functional.cross_entropy(model.lm_head(h[i,j]).float(),t,reduction='none')
        out[ix]=np.bincount(i.cpu().numpy(),weights=loss.cpu().numpy())/math.log(2)
    assert np.isfinite(out).all()
    return out
def contexts(words,masks):
    base=[enc(w) for w in words]
    mid=[enc(' '+w) for w in words]
    result=[]
    for m in masks:
        ids=()
        for j in np.flatnonzero(m[::-1]):
            ids+=(mid if ids else base)[j]
        result.append(ids or empty)
    return result
def run(batch):
    pairs={}
    look=[]
    for i,z,words,w in batch:
        n=len(words)
        p=curves(n,4)[1][1]
        masks=[np.arange(n)<k for k in range(n+1)]
        for seed in [42,123]:
            u=np.random.default_rng([seed,i,z]).random((25,n))
            masks.extend(u<p)
            masks.extend(u<4/n)
        y=enc(' '+w)
        xs=contexts(words,masks)
        assert xs[n]+y==enc(' '.join(words+[w]))
        key=[pairs.setdefault((x,y),len(pairs)) for x in xs]
        weights=np.array([1.])
        for v in p: weights=np.convolve(weights,[1-v,v])
        look.append((i,z,n,key,weights))
    s=score(list(pairs))
    for i,z,n,key,weights in look:
        v=s[key]
        a=v[n+1:].reshape(2,2,25)
        yield [i,z,v[n],v[4],v[:n+1]@weights,*a.mean(2).ravel()]
if __name__=='__main__':
    start=time.time()
    with (OUT/'NS_input.csv').open(encoding='utf8') as f: rows=list(csv.DictReader(f))
    for i in range(1,11):
        path=OUT/f'NS_scores_{i}.csv'
        if path.exists():continue
        words=[r['word'] for r in rows if int(r['story'])==i]
        data=[(i,j+1,words[max(0,j-32):j],words[j]) for j in range(5,len(words))]
        temp=path.with_suffix('.part')
        with temp.open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow('story zone full window suffix decay42 uniform42 decay123 uniform123'.split())
            for k in range(0,len(data),64):
                w.writerows(run(data[k:k+64]))
                f.flush()
                if k%256==0: print(i,k,round(time.time()-start,1),flush=True)
        temp.replace(path)
