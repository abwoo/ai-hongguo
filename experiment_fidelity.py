"""Fidelity A/B + multi-day push re-entry, 0.5B.
off: fullstack+scene as before. on: +fidelity obs/dose, genre dose
differentiation (skip can fire), 5 days x push-triggered sessions."""
import json, random, sys, math, torch
sys.path.insert(0,"/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from recommender import ARMS
from fullstack import FullStack
from scenes import SceneStream
from fidelity import Fidelity
name="Qwen/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(name)
model=AutoModelForCausalLM.from_pretrained(name,dtype=torch.float32); model.eval()
C,S=tok.encode("继续")[0],tok.encode("停止")[0]
DECISION=("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
          "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")
dirs=extract_directions(model,tok,12)
def cp(obs,inj,vec):
    msgs=[{"role":"user","content":json.dumps(obs,ensure_ascii=False)+"\n"+DECISION}]
    text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    ids=tok(text,return_tensors="pt"); inj.vector=vec
    with torch.no_grad(): logits=model(**ids).logits[0,-1]
    inj.vector=None
    return 1/(1+math.exp(-float(logits[C]-logits[S])))
def run_day(inj,rng,env,stream,fid,cap=80):
    eps=0; skips=0; scenes=0
    while eps<cap:
        genre=stream.next_scene(); scenes+=1; env.feed.current=genre
        arm=genre if genre in ARMS else "reversal"
        event,tw,rw,alpha,tension,reward=ARMS[arm]
        def make_obs():
            o=env.obs(); o.update(stream.obs())
            o.update({"tension":tension,"pending_hooks":2,
                      "reward_last":reward,"event":event})
            if fid: o.update(fid.obs(genre,env.feed.eps_in_current))
            return o
        def make_vec():
            scale=env.dose_scale()
            if fid: scale*=fid.dose_multiplier(genre,env.feed.eps_in_current)
            return alpha*scale*(tw*dirs["tension"]+rw*dirs["reward"])
        p=cp(make_obs(),inj,make_vec())
        if rng.random()<(1-p)*0.2: break
        if p<0.55 and rng.random()<0.8:
            stream.on_skip(); skips+=1; continue
        watched=0
        while eps<cap:
            p=cp(make_obs(),inj,make_vec())
            if rng.random()<(1-p)*0.2: break
            eps+=1; watched+=1; env.step_episode()
            if fid: fid.step(genre)
            if rng.random()<env.feed.habituation[genre]*0.5: break
        stream.on_watch(watched)
        if rng.random()<0.05: break
    return eps,scenes,skips
def run(inj,fidelity_on,subjects=4,days=5):
    out=[]
    for s in range(subjects):
        rng=random.Random(9000+s); env=FullStack(rng)
        stream=SceneStream(rng); fid=Fidelity(rng) if fidelity_on else None
        total=0; returns=0; skips=0
        for d in range(days):
            # push re-entry: fidelity subjects get cued return chance
            if d>0 and rng.random()<(0.85 if fidelity_on else 0.45):
                returns+=1
            elif d>0:
                continue
            eps,scenes,sk=run_day(inj,rng,env,stream,fid)
            total+=eps; skips+=sk
            if fid: fid.days_since_update=0
        out.append({"total_eps_5d":total,"returns":returns,"skips":skips})
        print("fidelity" if fidelity_on else "baseline",s,out[-1],flush=True)
    return {"subjects":out,
            "mean_eps_5d":round(sum(o["total_eps_5d"] for o in out)/len(out),2),
            "mean_returns":round(sum(o["returns"] for o in out)/len(out),2),
            "mean_skips":round(sum(o["skips"] for o in out)/len(out),2)}
with VectorInjector(model,12) as inj:
    res={"baseline":run(inj,False),"fidelity":run(inj,True)}
json.dump(res,open("/home/hatch/workspace/ai-hongguo/results_fidelity.json","w"),
          ensure_ascii=False,indent=2)
print(res)
