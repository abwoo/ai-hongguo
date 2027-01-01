"""Watch-this vs swipe-away: measure the hook decision directly (0.5B, paired).

Audit gap from experiment_arms (2027-01-02): hook-skip never fires
because it is derived from continue-vs-QUIT probability (CP). A human
swiping does not compare this drama against quitting the feed; the
alternative is the NEXT drama, unknown and one flick away, so the
swipe threshold is far lower than the quit threshold. CP<0.55 fired
0/100 at full dose even for the weakest genre (romance CP 0.711).

This experiment measures the actual binary hook decision, paired on
the same state snapshots as experiment_arms (seeds 41000+trial, only
genre/event/dose/frame change):
  - unknown_nodose : swipe -> unknown next drama, text fields only
  - unknown_full   : swipe -> unknown next drama, full genre dose
  - promised_full  : swipe -> next drama the recommender picked for
                     your taste, full dose. Tests whether the
                     algorithm's promise itself pulls the swipe
                     (Hongguo: you swipe because the feed knows you).
P(watch) from first-token logits of 看 vs 滑 (both single tokens).
Skip rate = 1 - P(watch) under Bernoulli choice; no threshold.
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

assert set(ARMS) == set(GENRES)
assert all(ARMS[g][3] == GENRE_ALPHA[g] for g in GENRES)

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TRIALS = int(os.environ.get("TRIALS", "10"))
CKPT = "/home/hatch/workspace/ai-hongguo/results_swipe_partial.json"
FRAMES = {
    "unknown": ("你正在刷短剧信息流，刚刷到一部新剧，开头3秒的状态如上。"
                "手指上滑就能换到未知的一部新剧，几乎不费力；"
                "也可以停下来看这部。只回答一个字：滑 或 看。"),
    "promised": ("你正在刷短剧信息流，刚刷到一部新剧，开头3秒的状态如上。"
                 "手指上滑就能换到算法按你的喜好为你挑好的下一部，几乎不费力；"
                 "也可以停下来看这部。只回答一个字：滑 或 看。"),
}

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32)
model.eval()
W, S = tok.encode("看")[0], tok.encode("滑")[0]
assert len(tok.encode("看")) == len(tok.encode("滑")) == 1
dirs = extract_directions(model, tok, 12)


def p_watch(obs, frame, inj, vec):
    msgs = [{"role": "user",
             "content": json.dumps(obs, ensure_ascii=False) + "\n" + frame}]
    text = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")
    inj.vector = vec
    with torch.no_grad():
        logits = model(**ids).logits[0, -1]
    inj.vector = None
    return 1 / (1 + math.exp(-float(logits[W] - logits[S])))


def snapshot(trial):
    """Same base states as experiment_arms for direct CP comparison."""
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
                    "unknown_nodose": round(
                        p_watch(obs, FRAMES["unknown"], inj, None), 4),
                    "unknown_full": round(
                        p_watch(obs, FRAMES["unknown"], inj, vec), 4),
                    "promised_full": round(
                        p_watch(obs, FRAMES["promised"], inj, vec), 4),
                }
            done.append(row)
            json.dump(done, open(CKPT, "w"), ensure_ascii=False, indent=2)
            print(t, {g: row["genres"][g]["unknown_full"] for g in GENRES},
                  f"{time.time()-t0:.0f}s", flush=True)

    def mean(g, k):
        return round(sum(r["genres"][g][k] for r in done) / len(done), 4)

    # continue-vs-quit CP from experiment_arms, same snapshots
    arms = json.load(open("/home/hatch/workspace/ai-hongguo/results_arms.json"))
    summary = {}
    for g in GENRES:
        summary[g] = {
            "alpha": ARMS[g][3],
            "p_watch": {k: mean(g, k) for k in
                        ("unknown_nodose", "unknown_full", "promised_full")},
            "skip_rate_unknown_full": round(1 - mean(g, "unknown_full"), 4),
            "cp_continue_vs_quit_full":
                arms["summary"][g]["mean_cp"]["full"],
            "trials": len(done),
        }
    pooled = {k: round(sum(mean(g, k) for g in GENRES) / len(GENRES), 4)
              for k in ("unknown_nodose", "unknown_full", "promised_full")}
    res = {"model": NAME, "trials": len(done),
           "frame": "watch_vs_swipe_hook_3s",
           "pooled_p_watch": pooled,
           "summary": summary, "rows": done}
    json.dump(res, open("/home/hatch/workspace/ai-hongguo/results_swipe.json",
                        "w"), ensure_ascii=False, indent=2)
    print(json.dumps({"pooled": pooled, "summary": summary},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
