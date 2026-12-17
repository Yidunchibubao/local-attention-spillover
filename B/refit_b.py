"""Paired sentence bootstrap, refitting OLS within the original fold assignment."""
from simulate_b import np,csv,OUT
a=np.genfromtxt(OUT/'scores_B.csv',delimiter=',',names=True)
assert len(a)==691
ids,first,ix=np.unique(a['sid'],return_index=True,return_inverse=True)
folds=a['fold'][first]
assert np.array_equal(folds[ix.ravel()],a['fold'])
rng=np.random.default_rng(42)
weights=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=2000)
weights=np.vstack([np.ones(len(ids)),weights])
def errors(key,outcome):
    # Unscaled OLS with intercept gives the same predictions as fold-wise scaling.
    x=np.column_stack([np.ones(len(a)),a['length'],a['freq'],a['n'],a[key],a[outcome]])
    gram=np.zeros((len(ids),6,6))
    np.add.at(gram,ix.ravel(),x[:,:,None]*x[:,None,:])
    def sums(w):
        return (w@gram.reshape(len(ids),36)).reshape(-1,6,6)
    total=sums(weights)
    sse=np.zeros(len(weights))
    for f in np.unique(folds):
        test=sums(weights*(folds==f))
        train=total-test
        b=np.linalg.solve(train[:,:5,:5],train[:,:5,5:])[:,:,0]
        v=np.column_stack([b,-np.ones(len(b))])
        sse+=np.einsum('bi,bij,bj->b',v,test,v)
    return sse

with (OUT/'refit_B.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['outcome','reference','gain_decay_pct','low','high'])
    for outcome in ['logSPR','N400']:
        decay=errors('decay',outcome)
        for key in ['window','uniform','suffix','full']:
            gain=100*(1-decay/errors(key,outcome))
            line=[outcome,key,gain[0],*np.percentile(gain[1:],[2.5,97.5])]
            print(line)
            w.writerow(line)
