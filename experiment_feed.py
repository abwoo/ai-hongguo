"""Single drama vs infinite feed switching. 0.5B, cap 80 total eps.
A single: one genre, decision each ep (quit = stop)
B feed: actions continue/swipe/quit via CP + swipe sampling;
  swipe when habituation high; quit friction (stop_p x0.2);
  novelty dose boost on eps 1-2 of each drama."""
import json, random, sys, math, torch
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from recommender import ARMS
from feed import Feed, GENRES
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32); model.eval()
C, S = tok.encode("继续")[0], tok.encode("停止")[0]
DECISION = ("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
            "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")
dirs = extract_directions(model, tok, 12)
def vec_for(genre, novelty=0.0):
    arm = genre if genre in ARMS else "reversal"
    event, tw, rw, alpha, tension, reward = ARMS[arm]
    return alpha*(1+0.5*novelty)*(tw*dirs["tension"]+rw*dirs["reward"]), event, tension, reward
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
        rng = random.Random(6000+s); feed = Feed(rng)
        feed.current = "reversal"; eps = 0
        for ep in range(cap):
            vec, event, tension, reward = vec_for(
                feed.current, feed.novelty_bonus(feed.current) if mode=="feed" else 0)
            obs = {"tension": tension, "pending_hooks": 2,
                   "reward_last": reward, "event": event}
            if mode == "feed": obs.update(feed.obs())
            p = cp(obs, inj, vec)
            if mode == "single":
                if rng.random() > p: break
            else:
                # quit only via friction-discounted stop; else continue
                # or swipe when habituated (variety seeking)
                if rng.random() < (1-p)*0.2: break
                if rng.random() < feed.habituation[feed.current]*0.8:
                    feed.swipe()
            eps += 1; feed.watch_episode()
        out.append({"total_eps": eps, "switches": feed.switches})
        print(mode, s, out[-1], flush=True)
    return {"sessions": out,
            "mean_eps": round(sum(o["total_eps"] for o in out)/len(out),2),
            "mean_switches": round(sum(o["switches"] for o in out)/len(out),2)}
with VectorInjector(model, 12) as inj:
    res = {m: run(m, inj) for m in ["single","feed"]}
json.dump(res, open("/home/hatch/workspace/ai-hongguo/results_feed.json","w"), indent=2)
print(res)
