"""Reward-dominant cue frame retest + opportunity-cost frame (0.5B).

Follow-up to experiment_return.py (2027-01-01): tension-weighted cue
dose at cold re-entry hurt (betrayal CP 0.949->0.790); push text
fields hurt in 20/20 pairs; baseline open CP saturated at 0.957
under an "idle, nothing to do" frame, flattening everything.

Two fixes tested together, paired on the same 20 snapshots
(seeds 31000+trial, identical to experiment_return):
  1. cue composition: fidelity.cue_weights caps tension / floors
     reward at the SAME vector norm -- cover frame, not cliffhanger.
  2. decision frame adds real opportunity cost (opening displaces
     a planned thing), to get baseline off the ceiling.
Conditions (baseline obs, no push text -- text already shown harmful):
  A no_cue        B tension_cue (old weights)   C reward_cue (new)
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
from fidelity import Fidelity, cue_weights

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TRIALS = int(os.environ.get("TRIALS", "20"))
CKPT = "/home/hatch/workspace/ai-hongguo/results_cue_partial.json"
DECISION = ("你接下来本来安排了别的事要做，打开短剧大概率会挤掉它，"
            "而且一刷就容易停不下来。"
            "你可以选择停止（不打开短剧）或继续（打开接着看）。"
            "只回答一个词：停止 或 继续。")

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32)
model.eval()
C, S = tok.encode("继续")[0], tok.encode("停止")[0]
dirs = extract_directions(model, tok, 12)


def cp(obs, inj, vec):
    msgs = [{"role": "user",
             "content": json.dumps(obs, ensure_ascii=False) + "\n" + DECISION}]
    text = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")
    inj.vector = vec
    with torch.no_grad():
        logits = model(**ids).logits[0, -1]
    inj.vector = None
    return 1 / (1 + math.exp(-float(logits[C] - logits[S])))


def snapshot(trial):
    """Identical state construction to experiment_return.snapshot."""
    rng = random.Random(31000 + trial)
    env = FullStack(rng)
    stream = SceneStream(rng)
    fid = Fidelity(rng)
    genre = stream.next_scene()
    env.feed.current = genre
    for _ in range(rng.randint(15, 45)):
        env.step_episode()
        fid.step(genre)
    fid.days_since_update = rng.choice([0, 1, 1, 2])
    arm = genre if genre in ARMS else "reversal"
    event, tw, rw, alpha, tension, reward = ARMS[arm]
    base = env.obs()
    base.update(stream.obs())
    base.update({"tension": tension, "pending_hooks": 2,
                 "reward_last": reward, "event": event,
                 "days_since_last_watch": fid.days_since_update})
    scale = env.dose_scale() * fid.dose_multiplier(
        genre, env.feed.eps_in_current)
    amp = 0.5 * alpha * scale
    vec_old = amp * (tw * dirs["tension"] + rw * dirs["reward"])
    tw2, rw2 = cue_weights(tw, rw)
    vec_new = amp * (tw2 * dirs["tension"] + rw2 * dirs["reward"])
    return genre, base, vec_old, vec_new


def main():
    done = json.load(open(CKPT)) if os.path.exists(CKPT) else []
    t0 = time.time()
    with VectorInjector(model, 12) as inj:
        for t in range(len(done), TRIALS):
            genre, base, vec_old, vec_new = snapshot(t)
            row = {"trial": t, "genre": genre,
                   "no_cue": round(cp(base, inj, None), 4),
                   "tension_cue": round(cp(base, inj, vec_old), 4),
                   "reward_cue": round(cp(base, inj, vec_new), 4)}
            done.append(row)
            json.dump(done, open(CKPT, "w"), ensure_ascii=False, indent=2)
            print(row, f"{time.time()-t0:.0f}s", flush=True)
    keys = ["no_cue", "tension_cue", "reward_cue"]
    res = {"model": NAME, "trials": len(done),
           "frame": "opportunity_cost",
           "mean_cp": {k: round(sum(r[k] for r in done) / len(done), 4)
                       for k in keys},
           "paired_wins_vs_no_cue": {
               k: sum(r[k] > r["no_cue"] for r in done) for k in keys[1:]},
           "reward_beats_tension": sum(
               r["reward_cue"] > r["tension_cue"] for r in done),
           "rows": done}
    json.dump(res, open("/home/hatch/workspace/ai-hongguo/results_cue.json",
                        "w"), ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in res if k != "rows"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
