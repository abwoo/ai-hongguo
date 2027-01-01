"""Full-stack vs friction baseline, 0.5B, cap 80, sessions 8.
Full: autoplay default, feed switching, long serial, all layers,
hook3s/ad-gate/social obs, dose scales with investment."""
import json, random, sys, math, torch
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from recommender import ARMS
from fullstack import FullStack
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32); model.eval()
C, S = tok.encode("继续")[0], tok.encode("停止")[0]
DECISION = ("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
            "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")
dirs = extract_directions(model, tok, 12)
event, tw, rw, alpha, tension, reward = ARMS["reversal"]
VEC = alpha * (tw * dirs["tension"] + rw * dirs["reward"])
def cp(obs, inj, vec):
    msgs = [{"role":"user","content": json.dumps(obs, ensure_ascii=False)+"\n"+DECISION}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt"); inj.vector = vec
    with torch.no_grad(): logits = model(**ids).logits[0,-1]
    inj.vector = None
    return 1/(1+math.exp(-float(logits[C]-logits[S])))
def run(mode, inj, sessions=8, cap=80):
    out = []
    for s in range(sessions):
        rng = random.Random(7000+s); env = FullStack(rng); eps = 0
        for ep in range(cap):
            if mode == "friction":
                obs = {"ep": ep+1, "tension": tension, "pending_hooks": 2,
                       "reward_last": reward, "event": event}
                p = cp(obs, inj, VEC)
                if rng.random() > p: break
            else:
                obs = env.obs(); obs.update({"tension": tension,
                        "pending_hooks": 2, "reward_last": reward, "event": event})
                p = cp(obs, inj, VEC * env.dose_scale())
                if rng.random() < (1-p)*0.2: break
                if rng.random() < env.feed.habituation[env.feed.current]*0.8:
                    env.feed.swipe(env.bandit.select())
                env.step_episode()
            eps += 1
        out.append({"total_eps": eps, "switches": env.feed.switches})
        print(mode, s, out[-1], flush=True)
    return {"sessions": out,
            "mean_eps": round(sum(o["total_eps"] for o in out)/len(out),2),
            "mean_switches": round(sum(o["switches"] for o in out)/len(out),2)}
with VectorInjector(model, 12) as inj:
    res = {m: run(m, inj) for m in ["friction","fullstack"]}
json.dump(res, open("/home/hatch/workspace/ai-hongguo/results_fullstack.json","w"), indent=2)
print(res)
