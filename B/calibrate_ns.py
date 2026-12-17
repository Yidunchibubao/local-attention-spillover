from score_ns import OUT,np,csv,curves,score,contexts,enc
with open('scores_A.csv',encoding='utf8') as f:
    rows=[r for r in csv.DictReader(f) if not r['exclude'] and int(r['n'])>4]
with (OUT/'scores_B.csv').open() as f: exact=list(csv.DictReader(f))
assert len(rows)==len(exact)==691
errors=[]
for start in range(0,len(rows),64):
    pairs={}
    idx=[]
    for r in rows[start:start+64]:
        words=r['c0'].split(' ')
        n=len(words)
        p=curves(n,4)[1][1]
        u=np.random.default_rng([42,int(r['sid']),n]).random((100,n))
        masks=[np.ones(n,bool),np.arange(n)<4,*(u<p),*(u<4/n)]
        y=enc(' '+r['word'])
        idx.append([pairs.setdefault((x,y),len(pairs)) for x in contexts(words,masks)])
    v=score(list(pairs))[idx]
    for j,s in enumerate(v):
        r=exact[start+j]
        assert all(r[k]==rows[start+j][k] for k in ['sid','n'])
        errors.append([s[0]-float(r['full']),s[1]-float(r['window'])]+[s[t:t+m].mean()-float(r[key]) for t,key in [(2,'decay'),(102,'uniform')] for m in (20,50,100)])
e=np.array(errors)
with (OUT/'NS_calibration.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','bias','rmse','max_abs'])
    for k,x in zip('full window decay20 decay50 decay100 uniform20 uniform50 uniform100'.split(),e.T):
        row=[k,x.mean(),np.sqrt(np.mean(x*x)),abs(x).max()]
        print(row)
        w.writerow(row)
