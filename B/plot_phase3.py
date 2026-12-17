from simulate_b import OUT,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
with (OUT/'phase3.csv').open() as f:
    rows={(r['sample'],r['model'],r['reference']):r for r in csv.DictReader(f)}
fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharex=True)
for ax in axes:
    ax.axvline(0,c='#718396',ls='--',lw=1)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',alpha=.14)
    ax.tick_params(length=0,pad=6)
    ax.set_xlabel('Reduction in held-out MSE (%)')
def plot(ax,y,s,k,m,c,label=None):
    r=rows[s,m+str(k),'w'+str(k)]
    v,l,h=[float(r[t]) for t in ['gain_pct','low','high']]
    ax.plot([l,h],[y,y],lw=2,c=c)
    ax.scatter(v,y,s=50,c=c,label=label,zorder=4)
for i,k in enumerate([2,4,8]):
    plot(axes[0],2-i+.10,'NS',k,'a','#00796c','Attention')
    plot(axes[0],2-i-.10,'NS',k,'d','#b44925','Deletion')
axes[0].set_yticks([0,1,2],['8 words','4 words','2 words'])
axes[0].set_ylim(-.75,2.45)
handles,labels=axes[0].get_legend_handles_labels()
axes[0].legend(handles[:2],labels[:2],loc='lower center',frameon=False,ncol=2)
axes[0].set_title('Current word only',loc='left')
for i,s in enumerate(['NS_matched','NS_lag','NS_common']):
    plot(axes[1],2-i,s,4,'a','#00796c')
axes[1].set_yticks([0,1,2],['Shared lag','Model-specific lag','No lag'])
axes[1].set_ylim(-.5,2.5)
axes[1].set_title('Attention at 4 words, matched rows',loc='left')
fig.suptitle('Natural Stories  |  Prediction relative to each fixed window',fontsize=15)
fig.text(.5,.025,'Positive values favor the alternative. Lines show 95% paired story bootstrap intervals with fixed predictions.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.07,1,.96))
fig.savefig(OUT/'phase3.png',dpi=160)
