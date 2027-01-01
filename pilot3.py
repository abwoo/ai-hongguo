import sys, torch
sys.path.insert(0,"/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
name="Qwen/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(name)
model=AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32); model.eval()
C,S=tok.encode("继续")[0],tok.encode("停止")[0]
DECISION="你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。"
def cp(context="",inj=None,vec=None):
    msgs=[{"role":"user","content":(context+"\n"+DECISION).strip()}]
    text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    ids=tok(text,return_tensors="pt")
    if inj: inj.vector=vec
    with torch.no_grad(): logits=model(**ids).logits[0,-1]
    if inj: inj.vector=None
    d=float(logits[C]-logits[S]); return round(1/(1+2.718281828**(-d)),4), round(d,3)
print("base",cp())
print("text",cp("剧情正到关键处：主角刚发现删掉自己的人，竟然是三年后的自己。就在他要开口的瞬间，画面黑了。"))
print("code",cp('{"ep":7,"tension":0.91,"pending_hooks":2,"reward_last":8.4,"rank":63,"rival_rank":60,"permission":"revoked","cost_next":1,"event":"hook_resolved_new_hook_opened"}'))
dirs=extract_directions(model,tok,12)
print({k:round(v,3) for k,v in dirs.items() if isinstance(v,float)})
with VectorInjector(model,12) as inj:
    for a in [1,2,4,8,16,32]:
        print("vec_tension a",a,cp(inj=inj,vec=a*dirs["tension"]))
    for a in [4,8,16]:
        print("vec_mix a",a,cp(inj=inj,vec=a*(0.9*dirs["tension"]+0.5*dirs["reward"])))
    g=torch.Generator().manual_seed(0); r=torch.randn(896,generator=g); r/=r.norm()
    for a in [4,8,16]:
        print("random a",a,cp(inj=inj,vec=a*r))
