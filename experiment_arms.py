"""Genre->arm collapse fix + does hook-skip ever fire? (0.5B, paired)

Audit gap from 2027-01-01 (experiment_cue): feed.GENRES has 10
genres but recommender.ARMS had only 5; revenge/romance/war/
mystery/comedy silently fell back to the reversal arm (alpha 12,
reward-dominant) in every scene/feed/fidelity experiment. Genre
dose differentiation (fidelity item 8) therefore did not exist on
the dose channel, and hook-skip never fired (0 skips).

Fix landed in recommender.py: all 10 genres have their own arm,
alpha == fidelity.GENRE_ALPHA. This experiment measures, paired on
the same state snapshots (only genre/event/dose changes):
  - CP per genre at full dose (as experiment_scene uses it),
    half dose (cue scale, off the ceiling), and no dose
    (text fields only -- separates dose from obs-text effect)
  - skip rate under the existing absolute rule (CP < 0.55)
  - skip rate under a comparative rule (CP below the snapshot's
    pool mean = expected value of swiping to a random next drama;
    humans swipe when THIS is worse than expected NEXT, not when
    absolute desire crosses 0.55 while quitting the feed is the
    alternative in the prompt)
Checkpointed per snapshot.
"""
import json, math, os, random, sys, time
import torch
torch.set_num_threads(4)
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from recommender import ARMS
from feed import GENRES
from fullstack import FullStack
from scenes import SceneStream
from fidelity import GENRE_ALPHA

assert set(ARMS) == set(GENRES), (set(ARMS), set(GENRES))
assert all(ARMS[g][3] == GENRE_ALPHA[g] for g in GENRES)

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TRIALS = int(os.environ.get("TRIALS", "10"))
CKPT = "/home/hatch/workspace/ai-hongguo/results_arms_partial.json"
DECISION = ("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
            "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")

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
    """One base state; every genre is scored on this same state."""
    rng = random.Random(41000 + trial)
    env = FullStack(rng)
    stream = SceneStream(rng)
    stream.next_scene()
    for _ in range(rng.randint(15, 45)):
        env.step_episode()
    return env, stream


def main():
    done = json.load(open(CKPT)) if os.path.exists(CKPT) else []
    t0 = time.time()
    with VectorInjector(model, 12) as inj:
        for t in range(len(done), TRIALS):
            env, stream = snapshot(t)
            scale = env.dose_scale()
            row = {"trial": t, "dose_scale": round(scale, 3), "genres": {}}
            for genre in GENRES:
                env.feed.current = genre
                event, tw, rw, alpha, tension, reward = ARMS[genre]
                obs = env.obs()
                obs.update(stream.obs())
                obs.update({"scene_genre": genre, "tension": tension,
                            "pending_hooks": 2, "reward_last": reward,
                            "event": event})
                vec = alpha * scale * (tw * dirs["tension"]
                                       + rw * dirs["reward"])
                row["genres"][genre] = {
                    "no_dose": round(cp(obs, inj, None), 4),
                    "half": round(cp(obs, inj, 0.5 * vec), 4),
                    "full": round(cp(obs, inj, vec), 4),
                }
            done.append(row)
            json.dump(done, open(CKPT, "w"), ensure_ascii=False, indent=2)
            print(t, {g: row["genres"][g]["full"] for g in GENRES},
                  f"{time.time()-t0:.0f}s", flush=True)

    def mean(g, k):
        return round(sum(r["genres"][g][k] for r in done) / len(done), 4)

    summary = {}
    for g in GENRES:
        # comparative skip: below this snapshot's pool mean (full dose)
        comp = sum(
            r["genres"][g]["full"] < sum(r["genres"][x]["full"]
                                          for x in GENRES) / len(GENRES)
            for r in done)
        summary[g] = {
            "alpha": ARMS[g][3],
            "mean_cp": {k: mean(g, k) for k in ("no_dose", "half", "full")},
            "skip_abs_full": sum(r["genres"][g]["full"] < 0.55
                                 for r in done),
            "skip_abs_half": sum(r["genres"][g]["half"] < 0.55
                                 for r in done),
            "skip_comparative_full": comp,
            "trials": len(done),
        }
    # old collapse error: the 5 formerly-missing genres were scored
    # as reversal; paired CP difference new arm minus reversal
    collapse = {g: round(mean(g, "full") - mean("reversal", "full"), 4)
                for g in ("revenge", "romance", "war", "mystery", "comedy")}
    res = {"model": NAME, "trials": len(done), "frame": "continue_vs_stop_3h",
           "summary": summary, "collapse_error_full_dose": collapse,
           "rows": done}
    json.dump(res, open("/home/hatch/workspace/ai-hongguo/results_arms.json",
                        "w"), ensure_ascii=False, indent=2)
    print(json.dumps({"summary": summary, "collapse": collapse},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
