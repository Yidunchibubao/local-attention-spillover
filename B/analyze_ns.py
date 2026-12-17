from simulate_b import np,csv,OUT
import re
with (OUT/'NS_input.csv').open(encoding='utf8') as f:
    a=list(csv.DictReader(f))
read=lambda key: np.array([float(r[key]) for r in a])
story=read('story').astype(int)
z=read('zone')
y=read('logRT')
freq=read('frequency')
ok=(read('missing')==0)&(read('mismatch')==0)
words=[r['word'] for r in a]
punct=np.array([bool(re.search(r'[.,?!:;]',w)) for w in words],float)
length=np.array(list(map(len,words)))
x=np.column_stack([length,np.log1p(freq),z,punct])
scores={}
for i in range(1,11):
    s=np.genfromtxt(OUT/f'NS_scores_{i}.csv',delimiter=',',names=True)
    mask=(story==i)&(z>5)
    assert np.array_equal(s['zone'],z[mask]) and (s['story']==i).all()
    for key in s.dtype.names[2:]:
        scores.setdefault(key,np.full(len(a),np.nan))[mask]=s[key]
for key in ['decay','uniform']:
    scores[key]=(scores[key+'42']+scores[key+'123'])/2
    print(key,'estimated 50-draw RMS noise',np.nanmean(((scores[key+'42']-scores[key+'123'])/2)**2)**.5)
def fit(m,lag,key):
    cols=[x]
    if key!='base':cols.append(scores[key])
    if lag:cols.extend([np.roll(v,1,axis=0) for v in list(cols)])
    X=np.column_stack(cols)[m]
    t=story[m]
    target=y[m]
    assert np.isfinite(X).all()
    pred=np.full(len(t),np.nan)
    for i in range(1,11):
        test=t==i
        train=X[~test]
        A=np.column_stack([np.ones(len(t)),(X-train.mean(0))/train.std(0)])
        pred[test]=A[test]@np.linalg.lstsq(A[~test],target[~test],rcond=None)[0]
    assert np.isfinite(pred).all()
    return np.bincount(t,weights=(pred-target)**2)[1:],pred
rng=np.random.default_rng(42)
draw=rng.multinomial(10,[.1]*10,20000)
def gain(e,r):return 100*(1-e/r)
with (OUT/'NS_results.csv').open('w',newline='') as f,(OUT/'NS_stories.csv').open('w',newline='') as g:
    w=csv.writer(f)
    u=csv.writer(g)
    w.writerow('analysis n model mse gain_base gain_window low high wins'.split())
    u.writerow('analysis story n base window decay uniform suffix full gain_window'.split())
    for label,m,lag in [('main',ok&(z>5),False),('lag',ok&np.roll(ok,1)&(z>6),True),('long',ok&(z>32),False),('positive',ok&(freq>0)&(z>5),False),('inclusive',z>5,False)]:
        E={}
        P={}
        for key in ['base','window','decay','uniform','suffix','full','decay42','decay123']:
            e,p=fit(m,lag,key)
            E[key]=e
            P[key]=p
            r=E.get('window',e)
            if key=='base':continue
            line=[label,m.sum(),key,e.sum()/m.sum(),gain(e.sum(),E['base'].sum()),gain(e.sum(),r.sum()),*np.percentile(gain(draw@e,draw@r),[2.5,97.5]),(e<r).sum()]
            w.writerow(line)
            if label=='main' or key=='decay':print(label,key,m.sum(),np.round(line[3:],5))
        for i in range(10):
            n=(story[m]==i+1).sum()
            u.writerow([label,i+1,n,*[E[k][i]/n for k in list(E)[:6]],gain(E['decay'][i],E['window'][i])])
        if label=='main':
            np.savetxt(OUT/'NS_predictions.csv',np.column_stack([story[m],z[m],y[m],*P.values()]),delimiter=',',header='story,zone,logRT,'+','.join(P),comments='')
            for k in ['uniform','suffix','full']:
                print('decay vs',k,gain(E['decay'].sum(),E[k].sum()),np.percentile(gain(draw@E['decay'],draw@E[k]),[2.5,97.5]))
