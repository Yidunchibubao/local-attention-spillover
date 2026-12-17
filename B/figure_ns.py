from simulate_b import np,OUT,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
with (OUT/'NS_stories.csv').open() as f:
    a=[float(r['gain_window']) for r in csv.DictReader(f) if r['analysis']=='main']
with (OUT/'NS_results.csv').open() as f:
    r=list(csv.DictReader(f))
fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4.8),gridspec_kw={'width_ratios':[1.12,1]})
teal='#006e65'
ink='#213652'
for i,x in enumerate(a):
    ax.plot([0,x],[i,i],color=teal if x>0 else ink,lw=2)
    ax.scatter(x,i,color=teal if x>0 else ink,s=38)
ax.set_yticks(range(10),[str(i+1) for i in range(10)])
ax.set_ylabel('Story')
ax.set_title('Held-out stories',loc='left',color=ink)
for i,k in enumerate(['decay','uniform','suffix','full']):
    row=next(u for u in r if u['analysis']=='main' and u['model']==k)
    v,l,h=[float(row[j]) for j in ['gain_window','low','high']]
    bx.plot([l,h],[i,i],color=ink,lw=2)
    bx.scatter(v,i,s=60,color=teal,zorder=4)
bx.set_yticks(range(4),['Decay','Uniform','Suffix','Full (≤32)'])
bx.set_title('Pooled estimates',loc='left',color=ink)
for x in [ax,bx]:
    x.invert_yaxis()
    x.margins(x=.12,y=.13)
    x.axvline(0,color='#8895a2',ls='--',lw=1)
    x.spines[:].set_visible(False)
    x.tick_params(length=0,pad=6)
    x.grid(axis='x',alpha=.15)
    x.set_xlabel('Reduction in MSE (%)')
fig.suptitle('Reading time prediction relative to a four-word window',fontsize=15,color=ink)
fig.text(.5,.025,'Left: exponential decay by story. Right: 95% story bootstrap intervals with fixed predictions. Positive values favor the alternative.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.08,1,.97))
fig.savefig(OUT/'NS_results.png',dpi=160)
