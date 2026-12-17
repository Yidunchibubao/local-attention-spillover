from spill import D,pd,np,compare
from mixed_b import fit,threadpool_limits
import json,hashlib
for entry in json.loads((D/'brown_manifest.json').read_text(encoding='utf-8-sig')):
    attr=entry['attributes']
    assert hashlib.sha256((D/attr['name']).read_bytes()).hexdigest()==attr['extra']['hashes']['sha256']
def read(part,extra=''):
    return pd.read_csv(D/f'brown_{part}.csv',sep=' ',quoting=3 if part=='X' else 0,keep_default_na=False,usecols=('subject word docid Word_Number fdur '+extra).split())
r=read('X','discpos unigramsurp')
idx=['docid','Word_Number','subject']
other=pd.concat([read('y_'+k) for k in ['train','test','dev']])
print('X/Y counts',len(r),len(other),flush=True)
assert not r.duplicated(idx).any() and not other.duplicated(idx).any()
match=r.merge(other,on=idx,suffixes=('','_y'))
assert len(match)==len(r)==len(other)
assert (match.word==match.word_y.str.replace(' ','',regex=False)).all() and np.allclose(match.fdur,match.fdur_y)
print('overlap',len(match),flush=True)
assert (r.discpos==r.Word_Number+1).all()
r=r.rename(columns={'docid':'story','discpos':'zone','subject':'reader','fdur':'rt'})
key=['story','zone']
assert r.groupby(key)[['word','unigramsurp']].nunique().max().max()==1
a=r.drop_duplicates(key).sort_values(key).copy()
a['length']=a.word.str.len()
a['freq']=-a.unigramsurp
a['punct']=a.word.str.contains('[.,?!:;]').astype(int)
a['fold']=a.story
r=r[(r.rt>100)&(r.rt<3000)].copy()
r['logRT']=np.log(r.rt)
a=a.merge(r.groupby(key).logRT.mean().reset_index(),on=key,how='left')
a['good']=a.logRT.notna()
print('retained',len(r),len(a),a.good.sum(),flush=True)
path=D/'brown_scores.csv'
if not path.exists():
    from attention_b import run,model
    from score_ns import score,enc
    model.float()
    res=[]
    for i,b in a.groupby('story'):
        ws=b.word.tolist()
        assert list(b.zone)==list(range(1,len(ws)+1))
        data=[(i,j+1,ws[max(j-32,0):j],ws[j]) for j in range(9,len(ws))]
        for j in range(0,len(data),64):
            batch=data[j:j+64]
            v=run(batch)
            w=score([(enc(' '.join(c[-4:])),enc(' '+t)) for _,_,c,t in batch])
            res.extend([[i,row[1],s[0],s[2],q] for row,s,q in zip(batch,v,w)])
        print(i,flush=True)
    pd.DataFrame(res,columns=key+['zero','a4','w4']).to_csv(path,index=False)
a=a.merge(pd.read_csv(path),on=key,validate='one_to_one')
assert len(a)==7188-9*13
with threadpool_limits(limits=1):
    compare(a,'Brown')
    fit(a,r,['none','lag1','lag3'],'Brown')
