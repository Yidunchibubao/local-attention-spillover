from simulate_b import OUT,np,csv
a=np.genfromtxt(OUT/'scores_B.csv',delimiter=',',names=True)
assert len(a)==691 and len(set(zip(a['sid'],a['n'])))==691
assert all(len(set(a['fold'][a['sid']==i]))==1 for i in set(a['sid']))
print('states',sum(2**a['n']),'mean gap',np.mean(a['decay']-a['mixture']))
ids,idx=np.unique(a['sid'],return_inverse=True)
rng=np.random.default_rng(42)
draws=rng.integers(len(ids),size=(10000,len(ids)))
with (OUT/'results_B.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['outcome','model','MSE','gain_vs_base_pct','gain_vs_window_pct','low','high'])
    for outcome in ['logSPR','N400']:
        y=a[outcome]
        err={}
        for key in ['base','window','full','decay','uniform','suffix','mixture']:
            x=np.column_stack([a[k] for k in ['length','freq','n']+([] if key=='base' else [key])])
            pred=np.full(len(y),np.nan)
            for fold in np.unique(a['fold']):
                test=a['fold']==fold
                train=x[~test]
                z=np.column_stack([np.ones(len(x)),(x-train.mean(0))/train.std(0)])
                pred[test]=z[test]@np.linalg.lstsq(z[~test],y[~test],rcond=None)[0]
            assert np.isfinite(pred).all()
            err[key]=(pred-y)**2
        def boot(e):
            return np.bincount(idx.ravel(),weights=e)[draws].sum(1)
        ref=boot(err['window'])
        for key,e in err.items():
            vals=[e.mean(),100*(1-e.sum()/err['base'].sum()),100*(1-e.sum()/err['window'].sum()),*np.percentile(100*(1-boot(e)/ref),[2.5,97.5])]
            print(outcome,key,np.round(vals,5))
            w.writerow([outcome,key,*vals])
