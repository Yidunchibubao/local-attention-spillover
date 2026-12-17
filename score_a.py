import csv, torch, math, hashlib
from transformers import GPT2LMHeadModel
from prepare_a import encode, save, Path

assert hashlib.sha256(Path("gpt2/model.safetensors").read_bytes()).hexdigest()=="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
device="cuda" if torch.cuda.is_available() else "cpu"
model=GPT2LMHeadModel.from_pretrained("gpt2",local_files_only=True,use_safetensors=True).eval().to(device)
@torch.inference_mode()
def score(batch,k):
    pairs=[(encode(r["c"+str(k)]),encode(" "+r["word"])) for r in batch]
    ids=torch.nn.utils.rnn.pad_sequence([torch.tensor(x+y) for x,y in pairs],batch_first=True).to(device)
    assert ids.shape[1]<=32
    ids=torch.nn.functional.pad(ids,(0,32-ids.shape[1]))
    logits=model(ids,use_cache=False).logits
    loss=torch.nn.functional.cross_entropy(logits[:,:-1].transpose(1,2),ids[:,1:],reduction="none").cpu()
    return [float(loss[i,len(x)-1:len(x)+len(y)-1].sum())/math.log(2) for i,(x,y) in enumerate(pairs)]

with open("inputs_A.csv",encoding="utf8") as f: rows=list(csv.DictReader(f))
for start in range(0,len(rows),32):
    batch=rows[start:start+32]
    for k in (0,2,4,8):
        for r,v in zip(batch,score(batch,k)):
            assert math.isfinite(v) and v>=0
            r["S"+str(k)]=v
            if int(r["n"])<=k: assert abs(v-r["S0"])<0.0002
save("scores_A.csv",rows)
print("Scored",len(rows),device)
