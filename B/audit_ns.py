from simulate_b import OUT,np,csv
from collections import defaultdict
import math
import fetch_ns
d=OUT/'NS'
def lines(file):
    with (d/file).open(encoding='utf8') as f:
        for l in f: yield l.rstrip('\r\n').split('\t')
tokens={}
for w,z,i in list(lines('naturalstories_RTS_all_stories.tok'))[1:]:
    k=int(i),int(z)
    assert k not in tokens
    tokens[k]=w
freq={}
for code,order,word,count,_ in lines('freqs_freqs-1.tsv'):
    i,z,t=code.split('.')
    if t=='word': freq[int(i),int(z)]=float(count) if count!='NA' else 0
whole={}
for code,w in lines('words.tsv'):
    i,z,t=code.split('.')
    if t=='whole':whole[int(i),int(z)]=w.replace(' ','').replace(chr(96)*2,'"').replace("''",'"')
rt=defaultdict(dict)
summary={}
it=lines('naturalstories_RTS_processed_RTs.tsv')
next(it)
for worker,_,correct,i,z,time,w,n,_,_,geo,_ in it:
    k=int(i),int(z)
    assert tokens[k]==w and 100<float(time)<3000 and int(correct)>4
    assert worker not in rt[k],k
    rt[k][worker]=math.log(float(time))
    summary[k]=int(n),math.log(float(geo))
print(len(tokens),len(rt),len(freq),sum(map(len,rt.values())),len(set().union(*rt.values())))
print('missing',len(set(tokens)-rt.keys()), 'frequency missing',len(set(tokens)-freq.keys()))
print([(tokens[3,z],len(rt[3,z])) for z in range(230,233)])
with (OUT/'NS_input.csv').open('w',encoding='utf8',newline='') as f:
    out=csv.writer(f)
    out.writerow('story zone word count logRT frequency mismatch missing'.split())
    for i in range(1,11):
        size=sum(j==i for j,z in tokens)
        print(i,size,tokens[i,1],tokens[i,size])
        for z in range(1,size+1):
            k=i,z
            v=list(rt[k].values())
            if v: assert len(v)==summary[k][0] and abs(np.mean(v)-summary[k][1])<1e-8
            out.writerow([i,z,tokens[k],len(v),np.mean(v) if v else '',freq.get(k,0),int(tokens[k]!=whole.get(k)),int(k not in freq)])
print('mismatch',sum(tokens[k]!=whole.get(k) for k in tokens))
