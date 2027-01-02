"""Fidelity translation v4: headroom scaling + cover noise (0.5B).

Same 20 paired snapshots as v3 (seeds 31000+trial). baseline and
v3_translated values are REUSED from results_fidelity_v3.json --
valid only if snapshot reconstruction is bit-identical, so each
trial asserts genre + v3 multipliers match the recorded row before
measuring anything new. New conditions (4 forwards/trial):
  v4_no_noise  headroom-scaled excess, deterministic cover
  v4           headroom + per-drama cover noise
               (uniform -0.1..+0.25, seeded 92000+trial for pairing;
               in live use drawn once per drama)
Hypotheses: (1) headroom removes romance-style overshoot, CP and
p_watch move back toward/above baseline where v3 dipped;
(2) cover noise spreads p_watch (hot cover rescues weak drama,
dull cover taxes strong) with small mean effect -- the clickbait
decoupling real Hongguo has and v3 lacked.
Checkpointed per trial.
"""
import json, math, os, random, sys, time
import torch
torch.set_num_threads(2)
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from recommender import ARMS
from fullstack import FullStack
from scenes import SceneStream
from fidelity import Fidelity, translated_multiplier_v4

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TRIALS = int(os.environ.get("TRIALS", "20"))
CKPT = "/home/hatch/workspace/ai-hongguo/results_fidelity_v4_partial.json"
V3 = json.load(open("/home/hatch/workspace/ai-hongguo/"
                    "results_fidelity_v3.json"))["rows"]
DECISION = ("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
            "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")
HOOK = ("你正在刷短剧信息流，刚刷到一部新剧，开头3秒的状态如上。"
        "手指上滑就能换到未知的一部新剧，几乎不费力；"
        "也可以停下来看这部。只回答一个字：滑 或 看。")

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32)
model.eval()
C, S = tok.encode("继续")[0], tok.encode("停止")[0]
W, SW = tok.encode("看")[0], tok.encode("滑")[0]
dirs = extract_directions(model, tok, 12)


def _prob(obs, frame, pos, neg, inj, vec):
    msgs = [{"role": "user",
             "content": json.dumps(obs, ensure_ascii=False) + "\n" + frame}]
    text = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")
    inj.vector = vec
    with torch.no_grad():
        logits = model(**ids, logits_to_keep=1).logits[0, -1]
    inj.vector = None
    return 1 / (1 + math.exp(-float(logits[pos] - logits[neg])))


def snapshot(trial):
    rng = random.Random(31000 + trial)
    env = FullStack(rng)
    stream = SceneStream(rng)
    fid = Fidelity(rng)
    genre = stream.next_scene()
    env.feed.current = genre
    for _ in range(rng.randint(15, 45)):
        env.step_episode()
        fid.step(genre)
    event, tw, rw, alpha, tension, reward = ARMS[genre]
    base = env.obs()
    base.update(stream.obs())
    base.update({"tension": tension, "pending_hooks": 2,
                 "reward_last": reward, "event": event})
    ep = env.feed.eps_in_current
    unit = tw * dirs["tension"] + rw * dirs["reward"]
    amp = alpha * env.dose_scale()
    noise = random.Random(92000 + trial).uniform(-0.1, 0.25)
    vecs = {
        "v4nn_cp": amp * translated_multiplier_v4(fid, genre, ep) * unit,
        "v4nn_hook": amp * translated_multiplier_v4(
            fid, genre, ep, at_hook=True) * unit,
        "v4_cp": amp * translated_multiplier_v4(
            fid, genre, ep, cover_noise=noise) * unit,
        "v4_hook": amp * translated_multiplier_v4(
            fid, genre, ep, at_hook=True, cover_noise=noise) * unit,
    }
    mult = {"v3_cp": round(fid.translated_multiplier(genre, ep), 3),
            "v3_hook": round(fid.translated_multiplier(
                genre, ep, at_hook=True), 3),
            "v4nn_cp": round(translated_multiplier_v4(fid, genre, ep), 3),
            "v4nn_hook": round(translated_multiplier_v4(
                fid, genre, ep, at_hook=True), 3),
            "v4_hook": round(translated_multiplier_v4(
                fid, genre, ep, at_hook=True, cover_noise=noise), 3)}
    return genre, base, vecs, mult, noise


def main():
    done = json.load(open(CKPT)) if os.path.exists(CKPT) else []
    t0 = time.time()
    with VectorInjector(model, 12) as inj:
        for t in range(len(done), TRIALS):
            genre, base, vecs, mult, noise = snapshot(t)
            ref = V3[t]
            assert genre == ref["genre"], (t, genre, ref["genre"])
            assert mult["v3_cp"] == ref["mult"]["v3_cp"], (t, mult, ref)
            assert mult["v3_hook"] == ref["mult"]["v3_hook"], (t, mult, ref)
            row = {"trial": t, "genre": genre, "mult": mult,
                   "cover_noise": round(noise, 3),
                   "cp_baseline": ref["cp_baseline"],
                   "pw_baseline": ref["pw_baseline"],
                   "cp_v3": ref["cp_v3_translated"],
                   "pw_v3": ref["pw_v3_translated"]}
            for cond, vec in (("v4_no_noise", vecs["v4nn_cp"]),
                              ("v4", vecs["v4_cp"])):
                row["cp_" + cond] = round(
                    _prob(base, DECISION, C, S, inj, vec), 4)
            for cond, vec in (("v4_no_noise", vecs["v4nn_hook"]),
                              ("v4", vecs["v4_hook"])):
                row["pw_" + cond] = round(
                    _prob(base, HOOK, W, SW, inj, vec), 4)
            done.append(row)
            json.dump(done, open(CKPT, "w"), ensure_ascii=False, indent=2)
            print(row, f"{time.time()-t0:.0f}s", flush=True)
    conds = ["baseline", "v3", "v4_no_noise", "v4"]
    n = len(done)
    res = {"model": NAME, "trials": n,
           "design": "paired snapshots seeds 31000+trial; baseline/v3 "
                     "reused from results_fidelity_v3.json after "
                     "asserting genre+multipliers reconstruct exactly; "
                     "cover noise uniform(-0.1,0.25) seed 92000+trial",
           "mean_cp": {k: round(sum(r["cp_" + k] for r in done) / n, 4)
                       for k in conds},
           "mean_p_watch": {k: round(sum(r["pw_" + k] for r in done) / n, 4)
                            for k in conds},
           "paired_wins": {
               f"{m}_{a}_vs_{b}": sum(r[f"{m}_{a}"] > r[f"{m}_{b}"]
                                      for r in done)
               for m in ("cp", "pw")
               for a, b in (("v4_no_noise", "v3"), ("v4", "v3"),
                            ("v4", "v4_no_noise"),
                            ("v4_no_noise", "baseline"),
                            ("v4", "baseline"))},
           "rows": done}
    json.dump(res, open("/home/hatch/workspace/ai-hongguo/"
                        "results_fidelity_v4.json", "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in res if k != "rows"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
