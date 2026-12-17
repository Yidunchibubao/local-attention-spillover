import numpy as np,pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parent
def ns():
    a=pd.read_csv(D/'NS_input.csv',keep_default_na=False)
    a=a[a.zone>9].copy().reset_index(drop=True)
    a['length']=a.word.str.len()
    a['punct']=a.word.str.contains('[.,?!:;]').astype(int)
    a['freq']=np.log1p(a.frequency)
    for prefix in ['attention','budget']:
        b=pd.concat([pd.read_csv(D/f'{prefix}_{i}.csv') for i in range(1,11)],ignore_index=True)
        assert np.array_equal(b.values[:,:2],a[['story','zone']].values)
        for k in (['zero','a4'] if prefix=='attention' else ['w4']):a[k]=b[k]
    a['good']=(a.missing+a.mismatch)==0
    a['fold']=a.story
    return a
def design(a):
    cols=['length','freq','punct','zero']
    m=a.good.copy()
    for lag in [1,2,3]:
        m &= a.good.shift(lag,fill_value=False)&(a.story==a.story.shift(lag))&(a.zone-a.zone.shift(lag)==lag)
        for c in cols:a[c+str(lag)]=a[c].shift(lag)
    a=a[m].copy().reset_index(drop=True)
    controls={'none':[],**{c:[c+'1'] for c in cols},'lexical':[c+'1' for c in cols[:3]]}
    for k in range(1,4):controls['lag'+str(k)]=[c+str(j) for j in range(1,k+1) for c in cols]
    for c in cols:controls['omit_'+c]=[t for t in controls['lag1'] if t!=c+'1']
    return a,{name:['length','freq','punct','zone']+v for name,v in controls.items()}
def compare(raw,label):
    a,controls=design(raw)
    g=a.fold.values
    y=a.logRT.values
    ids,inv=np.unique(a.story,return_inverse=True)
    draw=np.random.default_rng(42).integers(len(ids),size=(10000,len(ids)))
    out=[]
    for name,cols in controls.items():
        err={}
        for key in ['a4','zero','w4']:
            x=a[cols+[key]].values.astype(float)
            p=np.full(len(y),np.nan)
            for f in np.unique(g):
                m=g!=f
                z=np.column_stack([np.ones(len(x)),(x-x[m].mean(0))/x[m].std(0)])
                p[~m]=z[~m]@np.linalg.lstsq(z[m],y[m],rcond=None)[0]
            assert np.isfinite(p).all()
            err[key]=np.bincount(inv.ravel(),weights=(y-p)**2)
        for ref in ['w4','zero']:
            e,r=err['a4'],err[ref]
            lo,hi=np.percentile(100*(1-e[draw].sum(1)/r[draw].sum(1)),[2.5,97.5])
            out.append([name,len(a),len(ids),ref,100*(1-e.sum()/r.sum()),lo,hi,(e<r).sum(),e.sum()/len(a),r.sum()/len(a)])
    tab=pd.DataFrame(out,columns='control n groups reference gain low high wins mse ref_mse'.split())
    tab.to_csv(D/f'{label}_spill.csv',index=False)
    print(tab.iloc[:18,:8].round(3).to_string(index=False))
if __name__=='__main__':compare(ns(),'NS')
