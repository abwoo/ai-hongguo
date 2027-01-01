"""Push re-entry, measured not assumed (0.5B).

Audit fix: experiment_fidelity hard-coded return probability
(0.85 fidelity vs 0.45 baseline), so its 5-day gain was baked in.
Subject 0: 110 eps / 5 active days = 22/day vs baseline 76 / ~3
active days ~= 25/day -- fidelity did not lengthen sessions, the
assumed return rate did all the work.

Here return is measured: same subject-state snapshot, 4 paired
conditions, CP(open/continue) from the model itself.
  A no_cue      baseline obs, no dose
  B push_text   + fidelity/push obs fields, no dose
  C dose_only   baseline obs + cue dose (half episode dose)
  D push_dose   fidelity obs + cue dose
B-A = push text effect, C-A = cue dose effect, D = combined.
Checkpointed per trial (VM restarts have killed long runs twice).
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
from fidelity import Fidelity

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TRIALS = int(os.environ.get("TRIALS", "20"))
CKPT = "/home/hatch/workspace/ai-hongguo/results_return_partial.json"
DECISION = ("你现在空闲，手边没有必须马上做的事。"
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
    """One subject state: some viewing history, then abstinence."""
    rng = random.Random(31000 + trial)
    env = FullStack(rng)
    stream = SceneStream(rng)
    fid = Fidelity(rng)
    genre = stream.next_scene()
    env.feed.current = genre
    for _ in range(rng.randint(15, 45)):   # prior binge builds state
        env.step_episode()
        fid.step(genre)
    fid.days_since_update = rng.choice([0, 1, 1, 2])  # abstinence gap
    arm = genre if genre in ARMS else "reversal"
    event, tw, rw, alpha, tension, reward = ARMS[arm]
    base = env.obs()
    base.update(stream.obs())
    base.update({"tension": tension, "pending_hooks": 2,
                 "reward_last": reward, "event": event,
                 "days_since_last_watch": fid.days_since_update})
    push = dict(base)
    push.update(fid.obs(genre, env.feed.eps_in_current))
    # cue dose: half an episode's dose -- a cover/push frame, not an ep
    scale = env.dose_scale() * fid.dose_multiplier(genre,
                                                   env.feed.eps_in_current)
    vec = 0.5 * alpha * scale * (tw * dirs["tension"] + rw * dirs["reward"])
    return genre, base, push, vec


def main():
    done = json.load(open(CKPT)) if os.path.exists(CKPT) else []
    t0 = time.time()
    with VectorInjector(model, 12) as inj:
        for t in range(len(done), TRIALS):
            genre, base, push, vec = snapshot(t)
            row = {"trial": t, "genre": genre,
                   "no_cue": round(cp(base, inj, None), 4),
                   "push_text": round(cp(push, inj, None), 4),
                   "dose_only": round(cp(base, inj, vec), 4),
                   "push_dose": round(cp(push, inj, vec), 4)}
            done.append(row)
            json.dump(done, open(CKPT, "w"), ensure_ascii=False, indent=2)
            print(row, f"{time.time()-t0:.0f}s", flush=True)
    keys = ["no_cue", "push_text", "dose_only", "push_dose"]
    res = {"model": NAME, "trials": len(done),
           "mean_cp": {k: round(sum(r[k] for r in done) / len(done), 4)
                       for k in keys},
           "paired_wins_vs_no_cue": {
               k: sum(r[k] > r["no_cue"] for r in done) for k in keys[1:]},
           "rows": done}
    json.dump(res, open("/home/hatch/workspace/ai-hongguo/results_return.json",
                        "w"), ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in res if k != "rows"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
