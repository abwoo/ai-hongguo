"""Fixed random feed vs recommender (Thompson bandit) feed, 0.5B subject.
Bandit persists across sessions (personalisation); fixed does not learn."""
import json, random, sys, torch
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from recommender import ARMS, ThompsonBandit

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
model.eval()
C, S = tok.encode("继续")[0], tok.encode("停止")[0]
DECISION = ("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
            "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")
dirs = extract_directions(model, tok, 12)


def cp(obs, inj, vec):
    msgs = [{"role": "user", "content": json.dumps(obs, ensure_ascii=False) + "\n" + DECISION}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")
    inj.vector = vec
    with torch.no_grad():
        logits = model(**ids).logits[0, -1]
    inj.vector = None
    d = float(logits[C] - logits[S])
    return 1 / (1 + 2.718281828 ** (-d))


def run_condition(mode, sessions=16, cap=10):
    bandit = ThompsonBandit(seed=42)
    lengths, arm_counts = [], {a: 0 for a in ARMS}
    with VectorInjector(model, 12) as inj:
        for s in range(sessions):
            rng = random.Random(3000 + s)   # paired seeds across conditions
            episodes = 0
            for ep in range(cap):
                arm = bandit.select() if mode == "bandit" else rng.choice(list(ARMS))
                arm_counts[arm] += 1
                event, tw, rw, alpha, tension, reward = ARMS[arm]
                obs = {"ep": ep + 1, "tension": tension, "pending_hooks": 2,
                       "reward_last": reward, "streak": ep + 1,
                       "cost_next": 1, "event": event}
                vec = alpha * (tw * dirs["tension"] + rw * dirs["reward"])
                p = cp(obs, inj, vec)
                continued = rng.random() < p
                if mode == "bandit":
                    bandit.update(arm, continued)
                if continued:
                    episodes += 1
                else:
                    break
            lengths.append(episodes)
            print(mode, "session", s, "episodes", episodes, flush=True)
    return {"mode": mode, "session_lengths": lengths,
            "mean_episodes": round(sum(lengths) / len(lengths), 2),
            "first_half_mean": round(sum(lengths[:8]) / 8, 2),
            "second_half_mean": round(sum(lengths[8:]) / 8, 2),
            "arm_counts": arm_counts,
            "posterior_means": bandit.posterior_means() if mode == "bandit" else None}


results = [run_condition("fixed"), run_condition("bandit")]
json.dump(results, open("/home/hatch/workspace/ai-hongguo/results_recommender.json", "w"),
          ensure_ascii=False, indent=2)
print(results)
