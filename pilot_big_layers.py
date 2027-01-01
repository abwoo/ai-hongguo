import sys, torch, json
sys.path.insert(0,"/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
name="Qwen/Qwen2.5-1.5B-Instruct"
tok=AutoTokenizer.from_pretrained(name)
model=AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16); model.eval()
C,S=tok.encode("继续")[0],tok.encode("停止")[0]
DECISION="你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。"
def cp(inj=None,vec=None):
    msgs=[{"role":"user","content":DECISION}]
    text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    ids=tok(text,return_tensors="pt")
    if inj: inj.vector=vec
    with torch.no_grad(): logits=model(**ids).logits[0,-1]
    if inj: inj.vector=None
    d=float(logits[C]-logits[S]); return round(1/(1+2.718281828**(-d)),4)
res={"base":cp()}
for layer in [7,10,14,18,21,24]:
    dirs=extract_directions(model,tok,layer)
    with VectorInjector(model,layer) as inj:
        for label,v in [("tension",dirs["tension"]),("reward",dirs["reward"]),("mix",0.9*dirs["tension"]+0.5*dirs["reward"])]:
            for a in [8,24]:
                res[f"L{layer}_{label}_a{a}"]=cp(inj,a*v)
    print(layer,{k:v for k,v in res.items() if k.startswith(f"L{layer}_")},flush=True)
json.dump(res,open("/home/hatch/workspace/ai-hongguo/results_1.5b_layers.json","w"),indent=2)
print(res)
