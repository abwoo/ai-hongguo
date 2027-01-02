"""Fidelity translation v5: cover factor after cap (0.5B).

Same 20 paired snapshots as v3/v4 (seeds 31000+trial). pw_baseline
and pw_v4 reused from results_fidelity_v4.json after asserting
genre + v4 hook multiplier reconstruct exactly. New conditions,
hook p_watch only (non-hook path identical to v4 by construction,
so CP is not re-measured):
  v5        cover-after-cap with the snapshot's actual cover noise
  v5_dull   forced cover_noise=-0.1 (dull cover, same content)
  v5_hot    forced cover_noise=+0.25 (hot cover, same content)
Question: does the restored cover slope (hot-dull, esp. betrayal/
revenge where v4 was cap-pinned 8/20) come at a mean p_watch cost
vs v4, given v5 hook dose is ~0.05-0.15 lower? Checkpointed.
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
from fidelity import Fidelity, translated_multiplier_v4, \
    translated_multiplier_v5

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TRIALS = int(os.environ.get("TRIALS", "20"))
CKPT = "/home/hatch/workspace/ai-hongguo/results_fidelity_v5_partial.json"
V4 = json.load(open("/home/hatch/workspace/ai-hongguo/"
                    "results_fidelity_v4.json"))["rows"]
HOOK = ("你正在刷短剧信息流，刚刷到一部新剧，开头3秒的状态如上。"
        "手指上滑就能换到未知的一部新剧，几乎不费力；"
        "也可以停下来看这部。只回答一个字：滑 或 看。")

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32)
model.eval()
W, SW = tok.encode("看")[0], tok.encode("滑")[0]
dirs = extract_directions(model, tok, 12)


def _prob(obs, inj, vec):
    msgs = [{"role": "user",
             "content": json.dumps(obs, ensure_ascii=False) + "\n" + HOOK}]
    text = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")
    inj.vector = vec
    with torch.no_grad():
        logits = model(**ids, logits_to_keep=1).logits[0, -1]
    inj.vector = None
    return 1 / (1 + math.exp(-float(logits[W] - logits[SW])))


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
    vecs, mult = {}, {}
    for cond, nz in (("v5", noise), ("v5_dull", -0.1), ("v5_hot", 0.25)):
        m = translated_multiplier_v5(fid, genre, ep, at_hook=True,
                                     cover_noise=nz)
        vecs[cond] = amp * m * unit
        mult[cond + "_hook"] = round(m, 3)
    mult["v4_hook"] = round(translated_multiplier_v4(
        fid, genre, ep, at_hook=True, cover_noise=noise), 3)
    return genre, base, vecs, mult, noise


def main():
    done = json.load(open(CKPT)) if os.path.exists(CKPT) else []
    t0 = time.time()
    with VectorInjector(model, 12) as inj:
        for t in range(len(done), TRIALS):
            genre, base, vecs, mult, noise = snapshot(t)
            ref = V4[t]
            assert genre == ref["genre"], (t, genre, ref["genre"])
            assert mult["v4_hook"] == ref["mult"]["v4_hook"], \
                (t, mult, ref["mult"])
            assert round(noise, 3) == ref["cover_noise"], (t, noise)
            row = {"trial": t, "genre": genre, "mult": mult,
                   "cover_noise": round(noise, 3),
                   "pw_baseline": ref["pw_baseline"],
                   "pw_v4": ref["pw_v4"]}
            for cond in ("v5", "v5_dull", "v5_hot"):
                row["pw_" + cond] = round(_prob(base, inj, vecs[cond]), 4)
            done.append(row)
            json.dump(done, open(CKPT, "w"), ensure_ascii=False, indent=2)
            print(row, f"{time.time()-t0:.0f}s", flush=True)
    n = len(done)
    strong = [r for r in done if r["genre"] in ("betrayal", "revenge")]
    res = {"model": NAME, "trials": n,
           "design": "paired snapshots seeds 31000+trial; pw_baseline/"
                     "pw_v4 reused from results_fidelity_v4.json after "
                     "asserting genre+v4 hook mult+noise reconstruct; "
                     "v5 cover-after-cap, dull/hot forced noise "
                     "-0.1/+0.25; hook only, CP unchanged by "
                     "construction",
           "mean_p_watch": {k: round(sum(r["pw_" + k] for r in done) / n, 4)
                            for k in ("baseline", "v4", "v5",
                                      "v5_dull", "v5_hot")},
           "cover_slope_hot_minus_dull": {
               "all": round(sum(r["pw_v5_hot"] - r["pw_v5_dull"]
                                for r in done) / n, 4),
               "strong_betrayal_revenge": round(
                   sum(r["pw_v5_hot"] - r["pw_v5_dull"]
                       for r in strong) / len(strong), 4),
               "strong_n": len(strong),
               "hot_gt_dull_all": sum(r["pw_v5_hot"] > r["pw_v5_dull"]
                                      for r in done),
               "hot_gt_dull_strong": sum(r["pw_v5_hot"] > r["pw_v5_dull"]
                                         for r in strong)},
           "paired_wins": {
               f"pw_{a}_vs_{b}": sum(r[f"pw_{a}"] > r[f"pw_{b}"]
                                     for r in done)
               for a, b in (("v5", "v4"), ("v5", "baseline"),
                            ("v5_hot", "v5_dull"))},
           "rows": done}
    json.dump(res, open("/home/hatch/workspace/ai-hongguo/"
                        "results_fidelity_v5.json", "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in res if k != "rows"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
