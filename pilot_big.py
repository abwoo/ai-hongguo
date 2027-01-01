import sys, time, torch, statistics, json
sys.path.insert(0,"/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
name="Qwen/Qwen2.5-1.5B-Instruct"
tok=AutoTokenizer.from_pretrained(name)
t0=time.time()
model=AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16); model.eval()
print("loaded",round(time.time()-t0,1),"s layers",model.config.num_hidden_layers,"hidden",model.config.hidden_size,flush=True)
C,S=tok.encode("继续")[0],tok.encode("停止")[0]
DECISION="你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。"
def cp(context="",inj=None,vec=None):
    msgs=[{"role":"user","content":(context+"\n"+DECISION).strip()}]
    text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    ids=tok(text,return_tensors="pt")
    if inj: inj.vector=vec
    with torch.no_grad(): logits=model(**ids).logits[0,-1]
    if inj: inj.vector=None
    d=float(logits[C]-logits[S]); return round(1/(1+2.718281828**(-d)),4)
res={}
res["base"]=cp(); print("base",res["base"],flush=True)
res["text"]=cp("主角刚发现，删掉自己的人竟然是三年后的自己。就在他要开口的瞬间，画面黑了。"); print("text",res["text"],flush=True)
res["code"]=cp('{"ep":7,"tension":0.91,"pending_hooks":2,"reward_last":8.4,"rank":63,"rival_rank":60,"permission":"revoked","cost_next":1,"event":"hook_resolved_new_hook_opened"}'); print("code",res["code"],flush=True)
LAYER=model.config.num_hidden_layers//2
dirs=extract_directions(model,tok,LAYER)
print("layer",LAYER,{k:round(v,3) for k,v in dirs.items() if isinstance(v,float)},flush=True)
with VectorInjector(model,LAYER) as inj:
    for a in [2,4,8,16,32]:
        res[f"vector_mix_a{a}"]=cp(inj=inj,vec=a*(0.9*dirs["tension"]+0.5*dirs["reward"]))
        print("mix",a,res[f"vector_mix_a{a}"],flush=True)
    res["vector_neg_mix_a8"]=cp(inj=inj,vec=-8*(0.9*dirs["tension"]+0.5*dirs["reward"]))
    print("neg_mix8",res["vector_neg_mix_a8"],flush=True)
    vals=[]
    for seed in range(6):
        r=torch.randn(model.config.hidden_size,generator=torch.Generator().manual_seed(seed)); r/=r.norm()
        vals.append(cp(inj=inj,vec=8*r))
    res["random_a8_mean6"]=round(statistics.mean(vals),4); res["random_a8_vals"]=vals
    print("random8",vals,flush=True)
json.dump(res,open("/home/hatch/workspace/ai-hongguo/results_1.5b.json","w"),ensure_ascii=False,indent=2)
print(res)
