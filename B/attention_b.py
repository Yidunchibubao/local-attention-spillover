from budget_b import data
from score_ns import OUT,model,torch,enc,curves,np,csv,math,time
from functools import lru_cache
@lru_cache(None)
def rate(n,k):
    return curves(n,min(k,n))[0] if k else 0.
def pack(words,w):
    chunks=[enc((' ' if j else '')+v) for j,v in enumerate(words+[w])]
    ids=sum(chunks,())
    assert ids==enc(' '.join(words+[w]))
    pos=[j for j,c in enumerate(chunks) for _ in c]
    return ids[:-1],pos[:-1],chunks[-1],len(words)
@torch.inference_mode()
def run(batch,check=False):
    rows=[pack(ws,w) for _,_,ws,w in batch]
    width=max(len(x) for x,_,_,_ in rows)
    ids=torch.tensor([x+(0,)*(width-len(x)) for x,_,_,_ in rows],device='cuda')
    pos=torch.tensor([p+[n+1]*(width-len(p)) for _,p,_,n in rows],device='cuda')
    dist=pos[:,:,None]-pos[:,None,:]
    future=torch.ones((width,width),dtype=torch.bool,device='cuda').triu(1)
    i,j,t=torch.tensor([(a,len(x)-len(y)+b,v) for a,(x,_,y,n) in enumerate(rows) for b,v in enumerate(y)],device='cuda').T
    out=[]
    for k in [0,2,4,8]:
        lam=torch.tensor([rate(n,k) for _,_,_,n in rows],device='cuda')
        bias=(-lam[:,None,None]*dist).masked_fill(future,float('-inf'))[:,None].to(model.dtype)
        h=model.transformer(ids,attention_mask=bias,use_cache=False).last_hidden_state
        if check:
            if k==0:
                ref=model.transformer(ids,use_cache=False).last_hidden_state
                print('zero mask max hidden difference',float((ref-h).abs().max()))
                assert torch.allclose(ref,h,atol=.001,rtol=.001)
            changed=ids.clone()
            changed[:,4:]=1234
            alt=model.transformer(changed,attention_mask=bias,use_cache=False).last_hidden_state
            assert torch.equal(alt[:,:4],h[:,:4])
        loss=torch.nn.functional.cross_entropy(model.lm_head(h[i,j]).float(),t,reduction='none')
        out.append(np.bincount(i.cpu().numpy(),weights=loss.cpu().numpy())/math.log(2))
    assert np.isfinite(out).all() and np.any(abs(out[0]-out[1])>.001)
    return np.array(out).T
if __name__=='__main__':
    start=time.time()
    model.float()
    print('slopes', [rate(32,k) for k in [2,4,8]])
    with open('scores_A.csv',encoding='utf8') as f:
        ucl=[(int(r['sid']),int(r['n']),r['c0'].split(' '),r['word']) for r in csv.DictReader(f) if not r['exclude'] and int(r['n'])>4]
    for i,rows in [(0,ucl),*data()]:
        path=OUT/f'attention_{i}.csv'
        with path.with_suffix('.part').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow('item position zero a2 a4 a8'.split())
            for j in range(0,len(rows),64):
                b=rows[j:j+64]
                scores=run(b,i==1 and j==0)
                for r,v in zip(b,scores):w.writerow([*r[:2],*v])
        path.with_suffix('.part').replace(path)
        print(i,time.time()-start,flush=True)
