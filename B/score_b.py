import csv,sys,math,hashlib
from simulate_b import OUT,curves,np
sys.path.insert(0,str(OUT.parent))
from prepare_a import encode,tok
import torch
from transformers import GPT2LMHeadModel
assert hashlib.sha256((OUT.parent/'gpt2/model.safetensors').read_bytes()).hexdigest()=='248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'
device='cuda' if torch.cuda.is_available() else 'cpu'
model=GPT2LMHeadModel.from_pretrained('gpt2',local_files_only=True,use_safetensors=True).eval().to(device)

@torch.inference_mode()
def score(pairs):
    length=max(len(x)+len(y) for x,y in pairs)
    ids=torch.tensor([x+y+[0]*(length-len(x)-len(y)) for x,y in pairs],device=device)
    indexes=[(i,len(x)-1+j,t) for i,(x,y) in enumerate(pairs) for j,t in enumerate(y)]
    i,j,t=torch.tensor(indexes,device=device).T
    hidden=model.transformer(ids,use_cache=False).last_hidden_state
    loss=torch.nn.functional.cross_entropy(model.lm_head(hidden[i,j]),t,reduction='none')
    return np.bincount(i.cpu().numpy(),weights=loss.cpu().numpy())/math.log(2)

with open('scores_A.csv',encoding='utf8') as f:
    rows=[r for r in csv.DictReader(f) if not r['exclude'] and int(r['n'])>4]
cache={}
with (OUT/'scores_B.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('sid n fold length freq logSPR N400 full window decay uniform mixture suffix'.split())
    for ix,r in enumerate(rows):
        n=int(r['n'])
        words=r['c0'].split(' ')
        assert len(words)==n
        if n not in cache:
            masks=(np.arange(2**n)[:,None] & (1<<np.arange(n)))>0
            _,ps=curves(n,4)
            weights=np.array([np.where(masks,p,1-p).prod(axis=1) for p in ps])
            assert np.allclose(weights.sum(axis=1),1)
            cache[n]=masks,weights
        masks,weights=cache[n]
        target=encode(' '+r['word'])
        pairs=[]
        for m in masks:
            c=' '.join(w for w,keep in zip(words,m[::-1]) if keep)
            x=encode(c) if c else [tok.token_to_id('<|endoftext|>')]
            pairs.append((x,target))
        s=np.concatenate([score(pairs[i:i+128]) for i in range(0,len(pairs),128)])
        assert abs(s[-1]-float(r['S0']))<.001 and abs(s[15]-float(r['S4']))<.001
        window,decay,uniform=weights@s
        mix=-np.log2(weights[1]@np.exp2(-s))
        assert decay>=mix-1e-8
        suffix=np.bincount(masks.sum(axis=1),weights=weights[1])@s[(1<<np.arange(n+1))-1]
        writer.writerow([r[k] for k in 'sid n fold length freq logSPR N400'.split()]+[s[-1],window,decay,uniform,mix,suffix])
        if ix%100==0: print(ix,len(rows),device,flush=True)
print('done',len(rows))
