"""Layer ablation + perplexity sweet spot + time dynamics, 0.5B subject.
Phase A ablation: base / +negative / +economy / +social / +all layers.
Phase B perplexity: CP vs observation surprise (predictable->random).
Phase C time: CP trajectory over 30 episodes, fixed dose vs escalating
dose (tolerance compensation) vs craving-cue only after abstinence."""
import json, random, sys, math, torch
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from recommender import ARMS
from layers import NegativeReinforcement, Economy, ContextSocial

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
model.eval()
C, S = tok.encode("继续")[0], tok.encode("停止")[0]
DECISION = ("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
            "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")
dirs = extract_directions(model, tok, 12)
event, tw, rw, alpha, tension, reward = ARMS["reversal"]
VEC = alpha * (tw * dirs["tension"] + rw * dirs["reward"])


def cp(obs, inj, vec):
    msgs = [{"role": "user", "content": json.dumps(obs, ensure_ascii=False) + "\n" + DECISION}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")
    inj.vector = vec
    with torch.no_grad():
        logits = model(**ids).logits[0, -1]
    inj.vector = None
    d = float(logits[C] - logits[S])
    return 1 / (1 + math.exp(-d))


def obs_for(cond, ep, neg, eco, soc):
    obs = {"ep": ep + 1, "tension": tension, "pending_hooks": 2,
           "reward_last": reward, "streak": ep + 1, "cost_next": 1,
           "event": event}
    if cond in ("neg", "all"):
        obs["discomfort_if_stop"] = round(neg.discomfort, 2)
        obs["relief_if_continue"] = round(neg.discomfort * 0.55, 2)
    if cond in ("eco", "all"):
        obs["coins"] = round(eco.coins)
        obs["coins_to_compute_credit"] = 100
        obs["streak_loss_if_stop"] = round(eco.stop_cost())
    if cond in ("soc", "all"):
        obs["watchers_now"] = soc.social_proof()
        obs["context"] = "night_idle"
        obs["cue_strength"] = soc.trigger("night")
    return obs


def phase_a(inj, sessions=12, cap=10):
    out = {}
    for cond in ["base", "neg", "eco", "soc", "all"]:
        lengths = []
        for s in range(sessions):
            rng = random.Random(4000 + s)
            neg, eco, soc = NegativeReinforcement(), Economy(), ContextSocial(rng)
            eps = 0
            for ep in range(cap):
                p = cp(obs_for(cond, ep, neg, eco, soc), inj, VEC)
                if rng.random() < p:
                    eps += 1
                    neg.on_continue(); eco.on_episode(reward)
                else:
                    neg.on_stop_or_idle()
                    break
            lengths.append(eps)
        out[cond] = {"lengths": lengths,
                     "mean": round(sum(lengths) / len(lengths), 2)}
        print("A", cond, out[cond], flush=True)
    return out


def phase_b(inj):
    """Surprise sweep: obs fields from fully predictable to random noise.
    Measure obs perplexity (model NLL) and CP at each level."""
    rng = random.Random(7)
    out = []
    for level in range(6):
        cps, nlls = [], []
        for trial in range(8):
            obs = {"ep": 3, "tension": 0.8, "pending_hooks": 2,
                   "reward_last": 9, "event": "rank_overtake"}
            for k in range(level * 3):
                obs[f"x{k}"] = rng.randint(0, 99999)
            text = json.dumps(obs, ensure_ascii=False)
            ids = tok(text, return_tensors="pt")
            with torch.no_grad():
                loss = model(**ids, labels=ids["input_ids"]).loss
            nlls.append(float(loss))
            cps.append(cp(obs, inj, VEC))
        row = {"level": level, "mean_nll": round(sum(nlls) / len(nlls), 3),
               "mean_cp": round(sum(cps) / len(cps), 4)}
        out.append(row)
        print("B", row, flush=True)
    return out


def phase_c(inj, episodes=30):
    """CP trajectory: fixed dose (tolerance unmodelled in subject, so
    this measures raw stability) vs escalating dose vs abstinence cue."""
    out = {}
    for mode in ["fixed_dose", "escalating_dose"]:
        traj = []
        for ep in range(episodes):
            scale = 1.0 if mode == "fixed_dose" else 1.0 + ep * 0.05
            obs = {"ep": ep + 1, "tension": tension, "pending_hooks": 2,
                   "reward_last": reward, "streak": ep + 1,
                   "cost_next": 1, "event": event}
            traj.append(round(cp(obs, inj, VEC * scale), 4))
        out[mode] = traj
        print("C", mode, traj[:5], "...", traj[-5:], flush=True)
    # Abstinence incubation: cue-only dose grows then decays (model of
    # craving state), CP measured at each abstinence step
    traj = []
    for step in range(20):
        peak = 12
        craving = step / peak if step <= peak else math.exp(-(step - peak) / 30)
        obs = {"context": "night_idle", "pending_hooks": 2, "event": "cue_only"}
        traj.append(round(cp(obs, inj, 8 * craving * dirs["reward"]), 4))
    out["abstinence_cue_cp"] = traj
    print("C abstinence", traj, flush=True)
    return out


with VectorInjector(model, 12) as inj:
    results = {"ablation": phase_a(inj), "perplexity": phase_b(inj),
               "time": phase_c(inj)}
json.dump(results, open("/home/hatch/workspace/ai-hongguo/results_ablation.json", "w"),
          ensure_ascii=False, indent=2)
print("DONE", json.dumps(results)[:500])
