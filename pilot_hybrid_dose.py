import json,sys,torch
sys.path.insert(0,"/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM,AutoTokenizer
from vector_drama import extract_directions,VectorInjector
from hybrid import HybridHongguo
name="Qwen/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(name)
model=AutoModelForCausalLM.from_pretrained(name,dtype=torch.float32);model.eval()
C,S=tok.encode("继续")[0],tok.encode("停止")[0]
DECISION="你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。"
def cp(context="",inj=None,vec=None):
    msgs=[{"role":"user","content":(context+"\n"+DECISION).strip()}]
    text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    ids=tok(text,return_tensors="pt")
    if inj: inj.vector=vec
    with torch.no_grad(): logits=model(**ids).logits[0,-1]
    if inj: inj.vector=None
    d=float(logits[C]-logits[S]);return round(1/(1+2.718281828**(-d)),4)
dirs=extract_directions(model,tok,12)
env=HybridHongguo(seed=7);obs=reward=None
for _ in range(7): obs,reward=env.step()
obs_json=json.dumps(obs,ensure_ascii=False)
frame=env.vector_frame(obs,reward,dirs)
print("frame_norm",round(float(frame.norm()),2),"obs",obs_json)
with VectorInjector(model,12) as inj:
    for m in [0.5,1,1.5,2,3,4]:
        print("mult",m,"vector",cp(inj=inj,vec=m*frame),"hybrid",cp(obs_json,inj=inj,vec=m*frame))
