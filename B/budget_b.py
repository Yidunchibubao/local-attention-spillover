from score_ns import OUT, np, csv, contexts, enc, score, curves, time
from functools import lru_cache
@lru_cache(None)
def prob(n,k):
    return curves(n,k)[1][1]
def data():
    with (OUT/'NS_input.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    for i in range(1,11):
        words=[r['word'] for r in rows if int(r['story'])==i]
        yield i,[(i,j+1,words[max(0,j-32):j],words[j]) for j in range(9,len(words))]
def run(batch):
    pairs={}
    look=[]
    for i,z,words,w in batch:
        n=len(words)
        masks=[np.arange(n)<k for k in (2,4,8)]
        for seed in [42,123]:
            u=np.random.default_rng([seed,i,z]).random((25,n))
            for k in (2,8): masks.extend(u<prob(n,k))
        y=enc(' '+w)
        xs=contexts(words,masks)
        look.append([i,z,[pairs.setdefault((x,y),len(pairs)) for x in xs]])
    s=score(list(pairs))
    for i,z,key in look:
        v=s[key]
        yield [i,z,*v[:3],*v[3:].reshape(4,25).mean(1)]
if __name__=='__main__':
    start=time.time()
    for i,rows in data():
        path=OUT/f'budget_{i}.csv'
        if path.exists():continue
        temp=path.with_suffix('.part')
        with temp.open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow('story zone w2 w4 w8 d2a d8a d2b d8b'.split())
            for j in range(0,len(rows),64):
                w.writerows(run(rows[j:j+64]))
        temp.replace(path)
        print(i,time.time()-start,flush=True)
