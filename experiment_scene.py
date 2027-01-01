"""Scene-spliced stream vs fullstack feed, 0.5B, cap 80, sessions 6.
Scene: queue of dramas by learned interest; hook judgement each
scene, watch eps, splice next automatically.
v2 (2027-01-02): hook judgement uses measured watch-vs-swipe
probability + Bernoulli choice (scenes.hook_decision), not the old
CP<0.55 threshold that never fired (experiment_swipe.py). CP
(continue-vs-quit) now only drives quitting the feed."""
import json, os, random, sys, math, torch
torch.set_num_threads(4)
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from recommender import ARMS
from fullstack import FullStack
from scenes import SceneStream, hook_decision
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32); model.eval()
C, S = tok.encode("继续")[0], tok.encode("停止")[0]
W, SW = tok.encode("看")[0], tok.encode("滑")[0]
DECISION = ("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
            "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")
HOOK = ("你正在刷短剧信息流，刚刷到一部新剧，开头3秒的状态如上。"
        "手指上滑就能换到未知的一部新剧，几乎不费力；"
        "也可以停下来看这部。只回答一个字：滑 或 看。")
dirs = extract_directions(model, tok, 12)
def _prob(obs, frame, pos, neg, inj, vec):
    msgs = [{"role":"user","content": json.dumps(obs, ensure_ascii=False)+"\n"+frame}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt"); inj.vector = vec
    with torch.no_grad(): logits = model(**ids).logits[0,-1]
    inj.vector = None
    return 1/(1+math.exp(-float(logits[pos]-logits[neg])))
def cp(obs, inj, vec):
    return _prob(obs, DECISION, C, S, inj, vec)
def p_watch(obs, inj, vec):
    return _prob(obs, HOOK, W, SW, inj, vec)
def vec_for(genre, scale=1.0):
    arm = genre if genre in ARMS else "reversal"
    event, tw, rw, alpha, tension, reward = ARMS[arm]
    return alpha*scale*(tw*dirs["tension"]+rw*dirs["reward"]), event, tension, reward
def run(inj, sessions=6, cap=80):
    out = []
    for s in range(sessions):
        rng = random.Random(8000+s); env = FullStack(rng)
        stream = SceneStream(rng); eps = 0; scenes = 0; skips = 0
        hooks_by_genre = {}; skips_by_genre = {}; p_watch_sum = 0.0
        while eps < cap and scenes < 200:  # hook cap: dose floor
            genre = stream.next_scene(); scenes += 1
            env.feed.current = genre
            env.feed.eps_in_current = 0  # new drama: ep counter resets
            hooks_by_genre[genre] = hooks_by_genre.get(genre, 0) + 1
            vec, event, tension, reward = vec_for(genre, env.dose_scale())
            obs = env.obs(); obs.update(stream.obs())
            obs.update({"tension": tension, "pending_hooks": 2,
                        "reward_last": reward, "event": event})
            pw = p_watch(obs, inj, vec); p_watch_sum += pw
            if not hook_decision(pw, rng):
                stream.on_skip(); skips += 1
                skips_by_genre[genre] = skips_by_genre.get(genre, 0) + 1
                continue  # swipe to next
            watched = 0
            while eps < cap:
                obs = env.obs(); obs.update(stream.obs())
                obs.update({"tension": tension, "pending_hooks": 2,
                            "reward_last": reward, "event": event})
                p = cp(obs, inj, vec_for(genre, env.dose_scale())[0])
                if rng.random() < (1-p)*0.2: break
                eps += 1; watched += 1; env.step_episode()
                if rng.random() < env.feed.habituation[genre]*0.5: break
            stream.on_watch(watched)
            if rng.random() < 0.05: break
        out.append({"total_eps": eps, "scenes": scenes, "skips": skips,
                    "skip_rate": round(skips/scenes, 4) if scenes else 0,
                    "mean_p_watch": round(p_watch_sum/scenes, 4) if scenes else 0,
                    "hooks_by_genre": hooks_by_genre,
                    "skips_by_genre": skips_by_genre,
                    "watched_eps_by_genre": dict(stream.watched),
                    "top_genres": stream.obs()["top_genres"]})
        print("scene", s, out[-1], flush=True)
        json.dump(out, open("/home/hatch/workspace/ai-hongguo/"
                            "results_scene_v2_partial.json", "w"),
                  ensure_ascii=False, indent=2)
    tot_hooks = sum(o["scenes"] for o in out)
    tot_skips = sum(o["skips"] for o in out)
    return {"model": name, "version": "v2_watch_vs_swipe_hook",
            "sessions": out,
            "mean_eps": round(sum(o["total_eps"] for o in out)/len(out),2),
            "mean_scenes": round(sum(o["scenes"] for o in out)/len(out),2),
            "mean_skips": round(sum(o["skips"] for o in out)/len(out),2),
            "pooled_skip_rate": round(tot_skips/tot_hooks, 4) if tot_hooks else 0}
with VectorInjector(model, 12) as inj:
    res = run(inj)
json.dump(res, open("/home/hatch/workspace/ai-hongguo/results_scene_v2.json","w"),
          ensure_ascii=False, indent=2)
print(res)
