import csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent

def curves(n, k):
    assert 0 < k <= n
    d = np.arange(1, n+1)
    lo, hi = 0., 10.
    for _ in range(70):
        mid = (lo+hi)/2
        if np.exp(-mid*d).sum() > k:
            lo = mid
        else:
            hi = mid
    rate = 0. if n == k else hi
    p = np.array([d<=k, np.exp(-rate*d), np.full(n,k/n)])
    assert np.allclose(p.sum(axis=1), k, atol=1e-10, rtol=0)
    return rate, p

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1,2,figsize=(10,4),sharey=True)
    with (OUT/'memory_simulation.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['n','k','model','distance','theory','simulated'])
        for ax,n in zip(axes,[8,20]):
            rate, ps = curves(n,4)
            x = np.arange(1,n+1)
            for name,p,color in zip(['Window','Decay','Uniform'],ps,['#244666','#c34d25','#05786a']):
                empirical = (rng.random((100000,n))<p).mean(axis=0)
                assert abs(empirical-p).max()<.01
                print(n,name,round(rate,5),empirical.sum(),abs(empirical-p).max())
                w.writerows((n,4,name,*r) for r in zip(x,p,empirical))
                ax.plot(x,p,color=color,label=name,drawstyle='steps-mid' if name=='Window' else 'default')
                ax.scatter(x,empirical,color=color,s=18)
            ax.set(title=f'{n} prior words    /    λ = {rate:.3f}',xlabel='Distance in words',xticks=[1,4,8] if n==8 else [1,4,8,12,16,20])
            ax.grid(axis='y',alpha=.2)
            ax.spines[['right','top']].set_visible(False)
    axes[0].set_ylabel('Retention probability')
    axes[1].legend(frameon=False)
    fig.suptitle('Simulated memory   |   Four words retained on average',fontsize=15)
    fig.text(.5,.02,'Lines show predictions. Dots show frequencies over 100,000 draws per condition.',ha='center')
    fig.tight_layout(rect=(0,.06,1,.97))
    fig.savefig(OUT/'memory_decay_curves.png',dpi=170)
    with (OUT.parent/'inputs_A.csv').open(encoding='utf8') as f:
        rows=[r for r in csv.DictReader(f) if not r['exclude']]
    for k in [2,4,8,12]:
        sub=[r for r in rows if int(r['n'])>k]
        print(k,len(sub),len(set(r['sid'] for r in sub)))
    print('max',max(int(r['n']) for r in rows))
