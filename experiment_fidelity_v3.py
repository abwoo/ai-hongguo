"""Fidelity channel translation v3, paired snapshots (0.5B, 2027-01-02).

v2 A/B verdict: fidelity as obs TEXT raises p_watch (0.802->0.839)
but crushes continue CP (0.847->0.779, 3/3 paired) and cuts eps
per active day 28%. Cover/danmaku/coins are sensory/structural
channels for humans; as JSON fields the subject reads the运营
手段 and discounts it. v3 translates the same fields into dose
modulation (fidelity.Fidelity.translated_multiplier), obs carries
no fidelity fields.

Paired snapshot test before committing to a full 5-day A/B:
same 20 snapshots as experiment_cue (seeds 31000+trial), three
conditions, both decisions measured on each:
  baseline       base obs, plain arm dose
  v2_text        base+fidelity obs fields, dose_multiplier (v2 arm)
  v3_translated  base obs only, translated_multiplier
                 (hook variant for p_watch, plain for CP)
Frames identical to experiment_fidelity_v2 (连刷 DECISION, HOOK).
Hypothesis: v3 keeps v2's p_watch gain, removes its CP loss.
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
from fidelity import Fidelity

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TRIALS = int(os.environ.get("TRIALS", "20"))
CKPT = "/home/hatch/workspace/ai-hongguo/results_fidelity_v3_partial.json"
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
    vecs = {
        "baseline": amp * unit,
        "v2_text": amp * fid.dose_multiplier(genre, ep) * unit,
        "v3_cp": amp * fid.translated_multiplier(genre, ep) * unit,
        "v3_hook": amp * fid.translated_multiplier(
            genre, ep, at_hook=True) * unit,
    }
    text_obs = dict(base)
    text_obs.update(fid.obs(genre, ep))
    mult = {"v2": round(fid.dose_multiplier(genre, ep), 3),
            "v3_cp": round(fid.translated_multiplier(genre, ep), 3),
            "v3_hook": round(fid.translated_multiplier(
                genre, ep, at_hook=True), 3)}
    return genre, base, text_obs, vecs, mult


def main():
    done = json.load(open(CKPT)) if os.path.exists(CKPT) else []
    t0 = time.time()
    with VectorInjector(model, 12) as inj:
        for t in range(len(done), TRIALS):
            genre, base, text_obs, vecs, mult = snapshot(t)
            row = {"trial": t, "genre": genre, "mult": mult}
            for cond, obs, vec in (
                    ("baseline", base, vecs["baseline"]),
                    ("v2_text", text_obs, vecs["v2_text"]),
                    ("v3_translated", base, vecs["v3_cp"])):
                row["cp_" + cond] = round(
                    _prob(obs, DECISION, C, S, inj, vec), 4)
            for cond, obs, vec in (
                    ("baseline", base, vecs["baseline"]),
                    ("v2_text", text_obs, vecs["v2_text"]),
                    ("v3_translated", base, vecs["v3_hook"])):
                row["pw_" + cond] = round(
                    _prob(obs, HOOK, W, SW, inj, vec), 4)
            done.append(row)
            json.dump(done, open(CKPT, "w"), ensure_ascii=False, indent=2)
            print(row, f"{time.time()-t0:.0f}s", flush=True)
    conds = ["baseline", "v2_text", "v3_translated"]
    res = {"model": NAME, "trials": len(done),
           "design": "paired snapshots seeds 31000+trial, frames as fidelity v2",
           "mean_cp": {k: round(sum(r["cp_" + k] for r in done)
                                / len(done), 4) for k in conds},
           "mean_p_watch": {k: round(sum(r["pw_" + k] for r in done)
                                     / len(done), 4) for k in conds},
           "paired_wins_vs_baseline": {
               m + "_" + k: sum(r[m + "_" + k] > r[m + "_baseline"]
                                for r in done)
               for m in ("cp", "pw") for k in conds[1:]},
           "v3_beats_v2": {
               m: sum(r[m + "_v3_translated"] > r[m + "_v2_text"]
                      for r in done) for m in ("cp", "pw")},
           "rows": done}
    json.dump(res, open("/home/hatch/workspace/ai-hongguo/"
                        "results_fidelity_v3.json", "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in res if k != "rows"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
