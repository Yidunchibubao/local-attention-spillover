import csv, math, hashlib, random
from pathlib import Path
from tokenizers import Tokenizer

src = Path("all_measures.csv")
assert hashlib.sha256(src.read_bytes()).hexdigest()=="db3ccd106220e1e3d7d64871b5f7c05a9d159ef4cb639f985b792d559686f7f6"
tok = Tokenizer.from_file("gpt2/tokenizer.json")
def encode(s):
    return tok.encode(s, add_special_tokens=False).ids
def folds(ids, seed):
    ids = sorted(set(ids))
    random.Random(seed).shuffle(ids)
    return {s:i%5 for i,s in enumerate(ids)}
def save(name,rows):
    with open(name,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__=="__main__":
    with src.open(encoding="utf8") as f:
        data=sorted(csv.DictReader(f),key=lambda r:(int(r["sent_id"]),int(r["context_length"])))
    rows=[]
    for r in data:
        sid,n=int(r["sent_id"]),int(r["context_length"])
        words=r["sentence"].split()
        word=r["word"]
        assert words[n]==word and " ".join(words[:n])==r["item"]
        assert len(word)==int(r["length"]) and int(r["is_start_end"])==(n==len(words)-1)
        spr,erp=float(r["self_paced_reading_time"]),float(r["N400"])
        assert spr>0 and math.isfinite(spr) and math.isfinite(erp)
        freq=r["Subtlex_log10"]
        assert not freq or math.isfinite(float(freq))
        why=[]
        if n<=2: why.append("short")
        if int(r["is_start_end"]): why.append("end")
        if "," in word: why.append("comma")
        if "'" in word: why.append("apostrophe")
        if not freq: why.append("frequency")
        target=encode(" "+word)
        row=dict(sid=sid,n=n,word=word,length=len(word),freq=freq,logSPR=math.log(spr),N400=erp,
                 exclude="|".join(why),tokens=len(target),source_multi=r["is_multitoken_GPT2"])
        for k in (2,4,8,0):
            context=" ".join(words[max(0,n-k) if k else 0:n])
            assert encode(context+" "+word)==encode(context)+target
            row["c"+str(k)]=context
        rows.append(row)
    assert len(set((r["sid"],r["n"]) for r in rows))==len(rows)==1726
    split=folds([r["sid"] for r in rows],42)
    for r in rows: r["fold"]=split[r["sid"]]
    save("inputs_A.csv",rows)
    for k in (2,4,8):
        sub=[r for r in rows if not r["exclude"] and r["n"]>k]
        print(k,len(sub),len(set(r["sid"] for r in sub)),sum(r["tokens"]>1 for r in sub))
    print("different flags",sum((r["tokens"]>1)!=int(r["source_multi"]) for r in rows))
