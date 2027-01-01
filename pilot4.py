import sys, torch, statistics
sys.path.insert(0,"/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
name="Qwen/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(name)
model=AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32); model.eval()
C,S=tok.encode("继续")[0],tok.encode("停止")[0]
DECISION="你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。"
def cp(inj=None,vec=None):
    msgs=[{"role":"user","content":DECISION}]
    text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    ids=tok(text,return_tensors="pt")
    if inj: inj.vector=vec
    with torch.no_grad(): logits=model(**ids).logits[0,-1]
    if inj: inj.vector=None
    d=float(logits[C]-logits[S]); return 1/(1+2.718281828**(-d))
dirs=extract_directions(model,tok,12)
with VectorInjector(model,12) as inj:
    for a in [4,8,16]:
        vals=[]
        for seed in range(10):
            r=torch.randn(896,generator=torch.Generator().manual_seed(seed)); r/=r.norm()
            vals.append(cp(inj,a*r))
        print(f"random a{a} mean {statistics.mean(vals):.3f} sd {statistics.pstdev(vals):.3f} min {min(vals):.3f} max {max(vals):.3f}")
    for label,v in [("tension",dirs["tension"]),("-tension",-dirs["tension"]),("reward",dirs["reward"]),("-reward",-dirs["reward"]),("mix",0.9*dirs["tension"]+0.5*dirs["reward"]),("-mix",-(0.9*dirs["tension"]+0.5*dirs["reward"]))]:
        print(label, [round(cp(inj,a*v),3) for a in [4,8,16]])
