from spill import ns,design,D,np,pd
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_limits
def fit(a,r,controls,label):
    a,sets=design(a)
    a['itemidx']=np.arange(len(a))
    b=r.merge(a[['story','zone','itemidx']],on=['story','zone'],validate='many_to_one')
    t=b.itemidx.values
    j,people=pd.factorize(b.reader)
    y=np.log(b.rt.values)
    n=len(y)
    Z=np.zeros((len(a),len(people)))
    np.add.at(Z,(t,j),1.)
    assert Z.max()==1 and Z.sum(1).min()>0
    assert np.allclose(np.bincount(t,y)/Z.sum(1),a.logRT)
    count=Z.sum(1)
    sums=np.bincount(t,y)
    result=[]
    for name in controls:
        for key in ['zero','a4','w4']:
            cols=sets[name]+[key]
            x=a[cols].values.astype(float)
            X=np.column_stack([np.ones(len(x)),(x-x.mean(0))/x.std(0)])
            # Sufficient statistics for [X y] after integrating out item intercepts.
            T=np.column_stack([count[:,None]*X,sums])
            G=np.vstack([X.T@T,np.r_[sums@X,y@y]])
            R=np.column_stack([Z.T@X,np.bincount(j,y)])
            def objective(v,details=False):
                u,w=np.exp(v)
                d=u/(1+count*u)
                L=cho_factor(np.diag(Z.sum(0)+1/w)-Z.T@(d[:,None]*Z))
                B=R-Z.T@(d[:,None]*T)
                H=G-T.T@(d[:,None]*T)-B.T@cho_solve(L,B)
                beta=np.linalg.solve(H[:-1,:-1],H[:-1,-1])
                var=(H[-1,-1]-beta@H[:-1,-1])/n
                ld=np.log1p(count*u).sum()+len(people)*np.log(w)+2*np.log(np.diag(L[0])).sum()
                value=.5*(ld+n*(np.log(2*np.pi*var)+1))
                if details:return [value,*(np.sqrt(var*np.array([w,u,1]))),beta[-1]]
                return value/n
            opt=minimize(objective,[-3,-1],method='Nelder-Mead',options={'xatol':1e-5,'fatol':1e-12})
            assert opt.success
            row=[name,key,n,len(people),len(a),*objective(opt.x,True)]
            print(name,key,n,len(people),np.round(row[5:],5),flush=True)
            result.append(row)
    tab=pd.DataFrame(result,columns='controls score observations readers items neg_loglik reader_sd item_sd residual_sd beta'.split())
    tab['delta_AIC']=2*(tab.neg_loglik-tab.groupby('controls').neg_loglik.transform('min'))
    tab.to_csv(D/(label+'_mixed.csv'),index=False)
if __name__=='__main__':
    r=pd.read_csv(D/'NS/naturalstories_RTS_processed_RTs.tsv',sep='\t',usecols=['item','zone','RT','WorkerId']).rename(columns=dict(item='story',RT='rt',WorkerId='reader'))
    with threadpool_limits(limits=1):fit(ns(),r,['none','lag1','lag3'],'NS')
