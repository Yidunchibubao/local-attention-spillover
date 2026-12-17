from simulate_b import np,csv,OUT
def load(file):
    return np.genfromtxt(OUT/file,delimiter=',',names=True)
def compare(label,y,x,groups,folds,scores,ks,lag=False):
    ids,inv=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(42)
    draws=rng.multinomial(len(ids),[1/len(ids)]*len(ids),10000)
    err={}
    for key in ['base',*scores]:
        X=x if key=='base' else np.column_stack([x,scores[key]])
        if lag:
            prior=np.column_stack([x,scores['zero']]) if lag=='common' else X
            X=np.column_stack([X,np.roll(prior,1,axis=0)])
        keep=np.ones(len(y),bool)
        if lag:keep=lagmask
        assert np.isfinite(X[keep]).all()
        p=np.full(len(y),np.nan)
        for f in np.unique(folds):
            train=(folds!=f)&keep
            test=(folds==f)&keep
            A=np.column_stack([np.ones(len(y)),(X-X[train].mean(0))/X[train].std(0)])
            p[test]=A[test]@np.linalg.lstsq(A[train],y[train],rcond=None)[0]
        assert np.isfinite(p[keep]).all()
        err[key]=np.bincount(inv.ravel()[keep],weights=(p[keep]-y[keep])**2)
    for k in ks:
        w,d,a='w'+str(k),'d'+str(k),'a'+str(k)
        for key,ref in [(d,w),(a,w),(a,d),(a,'zero'),('zero',w),(w,'base')]:
            e,r=err[key],err[ref]
            g=100*(1-e.sum()/r.sum())
            low,high=np.percentile(100*(1-(draws@e)/(draws@r)),[2.5,97.5])
            writer.writerow([label,keep.sum(),k,key,ref,e.sum()/keep.sum(),g,low,high,(e<r).sum()])
            if label=='NS':
                for i,ei,ri in zip(ids,e,r):storywriter.writerow([int(i),k,key,ref,ei,ri,100*(1-ei/ri)])
            if key==a or key==d: print(label,key,ref,*np.round([g,low,high],3),(e<r).sum())
with (OUT/'phase3.csv').open('w',newline='') as f,(OUT/'phase3_stories.csv').open('w',newline='') as g:
    writer=csv.writer(f)
    writer.writerow('sample n k model reference mse gain_pct low high wins'.split())
    storywriter=csv.writer(g)
    storywriter.writerow('story k model reference sse ref_sse gain_pct'.split())
    u=load('scores_B.csv')
    h=load('attention_0.csv')
    assert np.array_equal(u['sid'],h['item']) and np.array_equal(u['n'],h['position'])
    print('UCL zero RMSE',np.mean((h['zero']-u['full'])**2)**.5)
    for key in ['logSPR','N400']:
        compare('UCL_'+key,u[key],np.column_stack([u[v] for v in ['length','freq','n']]),u['sid'],u['fold'],dict(zero=h['zero'],a4=h['a4'],d4=u['decay'],w4=u['window']),[4])
    with (OUT/'NS_input.csv').open(encoding='utf8') as inp:
        rows=[r for r in csv.DictReader(inp) if int(r['zone'])>9]
    b,h,s=[np.concatenate([load(f'{prefix}_{i}.csv') for i in range(1,11)]) for prefix in ['budget','attention','NS_scores']]
    s=s[s['zone']>9]
    story=np.array([int(r['story']) for r in rows])
    z=np.array([int(r['zone']) for r in rows])
    for table in (b,h,s):
        assert np.array_equal(story,table[table.dtype.names[0]]) and np.array_equal(z,table[table.dtype.names[1]])
    sel=np.array([r['missing']==r['mismatch']=='0' for r in rows])
    print('NS zero RMSE and window RMSE',*[np.mean((v-w)**2)**.5 for v,w in [(s['full'],h['zero']),(s['window'],b['w4'])]])
    X=np.array([[len(r['word']),np.log1p(float(r['frequency'])),int(r['zone']),int(any(c in r['word'] for c in '.,?!:;'))] for r in rows])[sel]
    Y=np.array([float(r['logRT']) for r in rows])[sel]
    vals={k:h[k][sel] for k in ['zero','a2','a4','a8']}
    for k in ['2','4','8']:
        vals['w'+k]=b['w'+k][sel]
        vals['d'+k]=((s['decay42']+s['decay123'])/2 if k=='4' else (b['d'+k+'a']+b['d'+k+'b'])/2)[sel]
    for lag in [False,True,'common']:
        lagmask=(z[sel]>10)&(np.diff(z[sel],prepend=0)==1)
        compare('NS_common' if lag=='common' else 'NS_lag' if lag else 'NS',Y,X,story[sel],story[sel],vals,[2,4,8],lag)
    compare('NS_matched',Y[lagmask],X[lagmask],story[sel][lagmask],story[sel][lagmask],{k:v[lagmask] for k,v in vals.items()},[4])
