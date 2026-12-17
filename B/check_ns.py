import csv
from simulate_b import np,OUT
with (OUT/'NS_input.csv').open(encoding='utf8') as f:
    raw={(int(r['story']),int(r['zone'])):r for r in csv.DictReader(f)}
a=np.genfromtxt(OUT/'NS_predictions.csv',delimiter=',',names=True)
assert len(a)==10195
t=a['story'].astype(int)
X=[]
for i,z,y in zip(t,a['zone'],a['logRT']):
    r=raw[i,int(z)]
    assert abs(y-float(r['logRT']))<1e-9
    X.append([1,len(r['word']),np.log1p(float(r['frequency'])),z,int(any(c in r['word'] for c in '.,?!:;'))])
def predict(key,omit):
    ss=[]
    for i in range(1,11):
        s=np.genfromtxt(OUT/f'NS_scores_{i}.csv',delimiter=',',names=True)
        v=s[key] if key=='window' else (s['decay42']+s['decay123'])/2
        ss.extend(v[a['zone'][t==i].astype(int)-6])
    M=np.column_stack([X,ss])
    y=a['logRT']
    pred=np.zeros(len(y))
    for i in range(1,11):
        train=(t!=i)&(t!=omit)
        pred[t==i]=M[t==i]@np.linalg.pinv(M[train])@y[train]
    if omit==0:assert np.allclose(pred,a[key],rtol=0,atol=1e-8)
    return ((pred[t!=omit]-y[t!=omit])**2).sum()
with (OUT/'NS_omit.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['omitted_story','gain_pct'])
    for i in range(11):
        v=100*(1-predict('decay',i)/predict('window',i))
        print(i,round(v,4))
        w.writerow([i,v])
