"""Fidelity A/B v2 + multi-day push re-entry, 0.5B (2027-01-02).

v1 was invalid three ways, all fixed here:
1. Return probability was first hard-coded (0.85/0.45), then taken
   from the idle-frame measurement (no_cue 0.9571 / push_dose
   0.9445) -- saturated baseline, tension cue. Now from the
   opportunity-cost frame (experiment_cue.py, 20 paired):
   baseline no_cue 0.8685, fidelity reward_cue 0.9809.
2. fidelity.dose_multiplier multiplied genre strength a second
   time (effective alpha^2/12). Fixed in fidelity.py; genre
   strength lives only in ARMS alpha.
3. Hook skip used CP<0.55 (continue-vs-quit), which fired 0/100.
   Now watch-vs-swipe p_watch + Bernoulli (scenes.hook_decision),
   same as scene v2. CP only drives quitting the feed.

Both arms share seeds per subject, hook rule, cap 80/day, 5 days.
Fidelity arm = +fidelity obs fields + cliffhanger/withdrawal dose
modulation + reward-cue return. Because return rates differ by
design (measured), the primary comparison is eps per ACTIVE day;
5-day total is reported with its decomposition (active days x
eps/active day) so a return-driven gain cannot masquerade as
longer sessions (the v1 error).
"""
import json, math, os, pickle, random, sys, time
import torch
torch.set_num_threads(2)  # re-measured 2027-01-02 at real prompt length
# (405 tokens, fullstack obs): 1/2/3/4 threads = 9.21/6.65/7.93/8.36 s
# per forward. The old "1.65 s/fwd" was a short-prompt measurement;
# at 405 tokens one subject is ~300 forwards ~ 33 min, and a VM
# restart mid-subject used to discard the whole subject (baseline
# subject 2 lost 21 min on 2027-01-02). Hence day-level checkpoint
# below: state pickled after each simulated day, resume loses at
# most one day. Pickle round-trip verified obs/rng/dose identical.
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from recommender import ARMS
from fullstack import FullStack
from scenes import SceneStream, hook_decision
from fidelity import Fidelity

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
CKPT = os.environ.get("FIDELITY_CKPT",
    "/home/hatch/workspace/ai-hongguo/results_fidelity_v2_partial.json")
DECISION = ("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
            "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")
HOOK = ("你正在刷短剧信息流，刚刷到一部新剧，开头3秒的状态如上。"
        "手指上滑就能换到未知的一部新剧，几乎不费力；"
        "也可以停下来看这部。只回答一个字：滑 或 看。")
_cue = json.load(open("/home/hatch/workspace/ai-hongguo/results_cue.json"))
RETURN_P = {False: _cue["mean_cp"]["no_cue"],
            True: _cue["mean_cp"]["reward_cue"]}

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
        # logits_to_keep=1: lm_head over all 405 positions dominated;
        # last-position logits identical (maxdiff 9.5e-06), 6.65->4.77
        # s/fwd at 2 threads (measured 2027-01-02). Same probabilities,
        # so subjects finished before this change stay comparable.
        logits = model(**ids, logits_to_keep=1).logits[0, -1]
    inj.vector = None
    return 1 / (1 + math.exp(-float(logits[pos] - logits[neg])))


def run_day(inj, rng, env, stream, fid, cap=80):
    eps = skips = hooks = 0
    pw_sum = cp_sum = 0.0
    cp_n = 0
    while eps < cap and hooks < 200:
        genre = stream.next_scene()
        hooks += 1
        env.feed.current = genre
        env.feed.eps_in_current = 0
        event, tw, rw, alpha, tension, reward = ARMS[genre]

        def make_obs():
            o = env.obs(); o.update(stream.obs())
            o.update({"tension": tension, "pending_hooks": 2,
                      "reward_last": reward, "event": event})
            if fid:
                o.update(fid.obs(genre, env.feed.eps_in_current))
            return o

        def make_vec():
            scale = env.dose_scale()
            if fid:
                scale *= fid.dose_multiplier(genre,
                                             env.feed.eps_in_current)
            return alpha * scale * (tw * dirs["tension"]
                                    + rw * dirs["reward"])

        pw = _prob(make_obs(), HOOK, W, SW, inj, make_vec())
        pw_sum += pw
        if not hook_decision(pw, rng):
            stream.on_skip(); skips += 1
            continue
        watched = 0
        while eps < cap:
            p = _prob(make_obs(), DECISION, C, S, inj, make_vec())
            cp_sum += p; cp_n += 1
            if rng.random() < (1 - p) * 0.2:
                break
            eps += 1; watched += 1
            env.step_episode()
            if fid:
                fid.step(genre)
            if rng.random() < env.feed.habituation[genre] * 0.5:
                break
        stream.on_watch(watched)
        if rng.random() < 0.05:
            break
    return {"eps": eps, "hooks": hooks, "skips": skips,
            "mean_p_watch": round(pw_sum / hooks, 4) if hooks else 0,
            "mean_cp": round(cp_sum / cp_n, 4) if cp_n else 0}


def run(inj, fidelity_on, subjects=3, days=5):  # 3/arm: ~1.6s/fwd, small sample
    key = "fidelity" if fidelity_on else "baseline"
    done = json.load(open(CKPT)) if os.path.exists(CKPT) else {}
    out = done.get(key, [])
    partial_path = CKPT + ".partial.pkl"
    for s in range(len(out), subjects):
        if os.path.exists(partial_path):
            st = pickle.load(open(partial_path, "rb"))
            assert st["key"] == key and st["subject"] == s, st.keys()
            rng, env, stream, fid = (st["rng"], st["env"],
                                     st["stream"], st["fid"])
            per_day, returns, start_day = (st["per_day"], st["returns"],
                                           st["next_day"])
            print(key, s, "resumed at day", start_day, flush=True)
        else:
            rng = random.Random(9000 + s)
            env = FullStack(rng); stream = SceneStream(rng)
            fid = Fidelity(rng) if fidelity_on else None
            per_day = []; returns = 0; start_day = 0
        for d in range(start_day, days):
            if d > 0:
                if rng.random() < RETURN_P[fidelity_on]:
                    returns += 1
                else:
                    pickle.dump({"key": key, "subject": s, "rng": rng,
                                 "env": env, "stream": stream, "fid": fid,
                                 "per_day": per_day, "returns": returns,
                                 "next_day": d + 1},
                                open(partial_path, "wb"))
                    continue
            per_day.append(run_day(inj, rng, env, stream, fid))
            if fid:
                fid.days_since_update = 0
            pickle.dump({"key": key, "subject": s, "rng": rng,
                         "env": env, "stream": stream, "fid": fid,
                         "per_day": per_day, "returns": returns,
                         "next_day": d + 1},
                        open(partial_path, "wb"))
            print(key, s, "day", d, "eps", per_day[-1]["eps"],
                  flush=True)
        total = sum(x["eps"] for x in per_day)
        row = {"total_eps_5d": total, "active_days": len(per_day),
               "returns": returns,
               "eps_per_active_day": round(total / len(per_day), 2)
               if per_day else 0,
               "skips": sum(x["skips"] for x in per_day),
               "hooks": sum(x["hooks"] for x in per_day),
               "per_day_eps": [x["eps"] for x in per_day],
               "mean_p_watch": round(
                   sum(x["mean_p_watch"] * x["hooks"] for x in per_day)
                   / max(1, sum(x["hooks"] for x in per_day)), 4),
               "mean_cp": round(
                   sum(x["mean_cp"] for x in per_day)
                   / max(1, len(per_day)), 4)}
        out.append(row)
        done[key] = out
        json.dump(done, open(CKPT, "w"), ensure_ascii=False, indent=2)
        if os.path.exists(partial_path):
            os.remove(partial_path)
        print(key, s, row, flush=True)
    n = len(out)
    return {"subjects": out,
            "mean_eps_5d": round(sum(o["total_eps_5d"] for o in out) / n, 2),
            "mean_active_days": round(
                sum(o["active_days"] for o in out) / n, 2),
            "mean_eps_per_active_day": round(
                sum(o["eps_per_active_day"] for o in out) / n, 2),
            "mean_returns": round(sum(o["returns"] for o in out) / n, 2),
            "mean_skips": round(sum(o["skips"] for o in out) / n, 2),
            "mean_p_watch": round(
                sum(o["mean_p_watch"] for o in out) / n, 4),
            "mean_cp": round(sum(o["mean_cp"] for o in out) / n, 4)}


if __name__ == "__main__":
    t0 = time.time()
    arm = os.environ.get("FIDELITY_ARM")  # baseline|fidelity|both
    with VectorInjector(model, 12) as inj:
        if arm in ("baseline", "fidelity"):
            print(run(inj, arm == "fidelity"), flush=True)
            raise SystemExit
        res = {"model": NAME, "version": "v2",
               "return_p": {str(k): v for k, v in RETURN_P.items()},
               "baseline": run(inj, False),
               "fidelity": run(inj, True),
               "elapsed_s": round(time.time() - t0)}
    json.dump(res, open("/home/hatch/workspace/ai-hongguo/"
                        "results_fidelity_v2.json", "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))
