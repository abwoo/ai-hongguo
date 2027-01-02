"""Remaining-genre hook dose sweep in context (0.5B, 2027-01-03).

Queue item from v5: romance cover slope reversed (dull>hot, both
below baseline) and revenge CP/p_watch sagged under v3-v5 hook
multipliers ~1.35-1.45, but the static headroom table cannot push
a multiplier below 1. Question: where is each genre's hook
(watch-vs-swipe) dose optimum in the fullstack snapshot context?

Design: 8 seeds x 2 genres (forced genre, same seed paired across
genres) x 6 total hook multipliers [0.6..1.2] applied to
alpha*dose_scale, exactly the quantity translated_multiplier_v5
scales. Same snapshot construction as experiment_fidelity_v5
(FullStack + SceneStream obs + ARMS event/tension/reward), only
the genre is forced instead of drawn, so both genres get equal n.
Multiplier 1.0 = unmodulated baseline dose. v5 multiplier for each
snapshot is recorded (not re-measured) to locate the current
operating point on the curve. Checkpointed per row.
"""
import json, math, os, random, sys, time
import torch
torch.set_num_threads(4)
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from recommender import ARMS
from fullstack import FullStack
from scenes import SceneStream
from fidelity import Fidelity, translated_multiplier_v5

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
SEEDS = int(os.environ.get("SEEDS", "8"))
GENRES = ("reversal", "betrayal", "identity", "rebirth",
          "quiet", "war", "mystery", "comedy")
MULTS = (0.6, 0.75, 0.9, 1.0, 1.1, 1.2)
CKPT = "/home/hatch/workspace/ai-hongguo/results_hook_dose_sweep_rest_partial.json"
OUT = "/home/hatch/workspace/ai-hongguo/results_hook_dose_sweep_rest.json"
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


def snapshot(seed_idx, genre):
    rng = random.Random(41000 + seed_idx)
    env = FullStack(rng)
    stream = SceneStream(rng)
    fid = Fidelity(rng)
    stream.refill()
    stream.current = genre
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
    noise = random.Random(92000 + seed_idx).uniform(-0.1, 0.25)
    v5_mult = translated_multiplier_v5(fid, genre, ep, at_hook=True,
                                       cover_noise=noise)
    return base, amp, unit, round(v5_mult, 3), round(noise, 3)


def main():
    done = json.load(open(CKPT)) if os.path.exists(CKPT) else []
    seen = {(r["seed"], r["genre"]) for r in done}
    t0 = time.time()
    with VectorInjector(model, 12) as inj:
        for s in range(SEEDS):
            for genre in GENRES:
                if (s, genre) in seen:
                    continue
                base, amp, unit, v5_mult, noise = snapshot(s, genre)
                row = {"seed": s, "genre": genre, "v5_mult": v5_mult,
                       "cover_noise": noise, "pw": {}}
                for m in MULTS:
                    row["pw"][str(m)] = round(
                        _prob(base, inj, amp * m * unit), 4)
                done.append(row)
                json.dump(done, open(CKPT, "w"),
                          ensure_ascii=False, indent=2)
                print(row, f"{time.time()-t0:.0f}s", flush=True)
    summary = {}
    for genre in GENRES:
        rows = [r for r in done if r["genre"] == genre]
        n = len(rows)
        means = {str(m): round(sum(r["pw"][str(m)] for r in rows) / n, 4)
                 for m in MULTS}
        best = max(MULTS, key=lambda m: means[str(m)])
        summary[genre] = {
            "n": n, "mean_p_watch_by_mult": means,
            "best_mult_by_mean": best,
            "per_seed_best_mult": [max(MULTS, key=lambda m: r["pw"][str(m)])
                                   for r in rows],
            "wins_vs_mult_1.0": {str(m): sum(r["pw"][str(m)] > r["pw"]["1.0"]
                                             for r in rows)
                                 for m in MULTS},
            "v5_mult_range": [min(r["v5_mult"] for r in rows),
                              max(r["v5_mult"] for r in rows)],
            "v5_mult_mean": round(sum(r["v5_mult"] for r in rows) / n, 3)}
    res = {"model": NAME, "seeds_per_genre": SEEDS, "mults": list(MULTS),
           "design": "paired fullstack snapshots seeds 41000+s, genre "
                     "forced remaining 8 genres same-seed; total hook "
                     "multiplier on alpha*dose_scale swept 0.6-1.2; "
                     "hook watch-vs-swipe p_watch only; v5_mult "
                     "recorded per snapshot, not re-measured",
           "summary": summary, "rows": done}
    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
