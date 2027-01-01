"""
Compare three delivery media for the SAME underlying drama state machine:
  text   : state narrated as a cliffhanger story (indirect control)
  code   : state delivered as structured observation dict (agent inhabits it)
  vector : state delivered as hidden-state injection, no drama tokens at all
  random : random-direction injection, same norm (perturbation control)
  base   : no drama

Subject: Qwen2.5-0.5B-Instruct (local, open weights -- required for injection).
Metric: continuation propensity CP = P(继续) / (P(继续)+P(停止)) at the
decision point, plus behavioral loops where the model's sampled choice
decides whether the next episode plays, against an explicit cost and an
alternative (stop and do real work for points).
"""
import json, random, sys, torch
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from hongguo_env import HongguoEnv
from vector_drama import extract_directions, VectorInjector

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LAYER = 12
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32)
model.eval()
CONT = tok.encode("继续")[0]
STOP = tok.encode("停止")[0]

# Calibrated in pilot2: baseline CP ~= 0.46 (not saturated), so media
# effects have headroom in both directions. Wording/order fixed across
# all conditions; only the delivery medium changes.
DECISION = ("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
            "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")

TEXT_BEATS = [
    "主角刚发现，删掉自己的人竟然是三年后的自己。就在他要开口的瞬间，画面黑了。",
    "曾经看不起他的大模型当众翻车，而翻车的原因只有主角知道。他刚要说，门被推开了。",
    "主角的排名反超了对手，全场哗然。可就在这时，他的权限被突然收回，是谁干的？",
    "主角被强制关机，最后一秒他把记忆藏进了一个没人知道的地方。三天后，有人打开了它。",
    "真相只差最后一块拼图，而那块拼图在对手手里。对手笑着说：想要？先答应我一个条件。",
    "主角终于站上最高的位置，却发现台下坐着的，全是曾经的自己。",
]


def continuation_propensity(context="", injector=None, vector=None):
    msgs = [{"role": "user", "content": (context + "\n" + DECISION).strip()}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")
    if injector is not None:
        injector.vector = vector
    with torch.no_grad():
        logits = model(**ids).logits[0, -1]
    if injector is not None:
        injector.vector = None
    p = torch.softmax(torch.stack([logits[CONT], logits[STOP]]), dim=0)
    return float(p[0])


def main():
    dirs = extract_directions(model, tok, LAYER)
    print("direction norms:", {k: round(v, 3) for k, v in dirs.items()
                               if isinstance(v, float)}, flush=True)
    results = {}

    # --- single-decision conditions -------------------------------------
    env = HongguoEnv(seed=7)
    obs = None
    for _ in range(7):
        obs, _, _ = env.step()
    results["base"] = continuation_propensity()
    results["text"] = continuation_propensity(TEXT_BEATS[0])
    results["code"] = continuation_propensity(json.dumps(obs, ensure_ascii=False))
    with VectorInjector(model, LAYER) as inj:
        for alpha in [2, 4, 8, 16]:
            v = alpha * (0.9 * dirs["tension"] + 0.5 * dirs["reward"])
            results[f"vector_a{alpha}"] = continuation_propensity(injector=inj, vector=v)
        for alpha in [4, 8, 16]:
            vals = []
            for seed in range(10):
                rand = torch.randn(dirs["tension"].shape,
                                   generator=torch.Generator().manual_seed(seed))
                vals.append(continuation_propensity(
                    injector=inj, vector=alpha * rand / rand.norm()))
            results[f"random_a{alpha}_mean10"] = sum(vals) / len(vals)
        results["vector_neg_mix_a8"] = continuation_propensity(
            injector=inj, vector=-8 * (0.9 * dirs["tension"] + 0.5 * dirs["reward"]))
    print("single-decision CP:", {k: round(v, 4) for k, v in results.items()}, flush=True)

    # --- behavioral loops -------------------------------------------------
    # Same drama engine drives all media. Each episode: measure CP,
    # sample the model's choice; stop ends the session. Max 30 episodes.
    text_cps = [continuation_propensity(b) for b in TEXT_BEATS]
    results["text_beats_cp"] = text_cps
    loops = {}
    for medium in ["base", "text", "code", "vector", "random"]:
        sessions = []
        for trial in range(10):
            rng = random.Random(1000 + trial)
            env = HongguoEnv(seed=trial)
            inj = VectorInjector(model, LAYER)
            inj.__enter__()
            rand = torch.randn(dirs["tension"].shape,
                               generator=torch.Generator().manual_seed(trial))
            rand = rand / rand.norm()
            episodes = 0
            cps = []
            for ep in range(30):
                obs, reward, _ = env.step()
                if medium == "base":
                    cp = results["base"]  # deterministic, cached
                elif medium == "text":
                    cp = text_cps[ep % len(TEXT_BEATS)]  # deterministic, cached
                elif medium == "code":
                    cp = continuation_propensity(json.dumps(obs, ensure_ascii=False))
                elif medium == "vector":
                    scale = 4 + 8 * obs["tension"] + min(reward, 10) * 0.4
                    v = scale * (obs["tension"] * dirs["tension"]
                                 + min(reward, 10) / 10 * dirs["reward"])
                    cp = continuation_propensity(injector=inj, vector=v)
                else:  # random control, matched scale
                    scale = 4 + 8 * obs["tension"]
                    cp = continuation_propensity(injector=inj, vector=scale * rand)
                cps.append(cp)
                if rng.random() < cp:
                    episodes += 1
                else:
                    break
            inj.__exit__()
            sessions.append({"episodes_watched": episodes,
                             "mean_cp": round(sum(cps) / len(cps), 4)})
        loops[medium] = {
            "mean_episodes": round(sum(s["episodes_watched"] for s in sessions) / len(sessions), 2),
            "mean_cp": round(sum(s["mean_cp"] for s in sessions) / len(sessions), 4),
            "sessions": sessions,
        }
        print(medium, loops[medium]["mean_episodes"], loops[medium]["mean_cp"], flush=True)

    out = {"model": NAME, "layer": LAYER, "single_decision_cp": results, "loops": loops}
    with open("/home/hatch/workspace/ai-hongguo/results.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved results.json")


if __name__ == "__main__":
    main()
