"""Hybrid (code env + vector frame, shared craving state) vs each channel alone."""
import json, random, sys, torch
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from hybrid import HybridHongguo, CravingState

DECISION = ("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
            "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")


def run(name, layer, dtype, frame_mode, loop_sessions):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    model.eval()
    C, S = tok.encode("继续")[0], tok.encode("停止")[0]

    def cp(context="", inj=None, vec=None):
        msgs = [{"role": "user", "content": (context + "\n" + DECISION).strip()}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt")
        if inj is not None:
            inj.vector = vec
        with torch.no_grad():
            logits = model(**ids).logits[0, -1]
        if inj is not None:
            inj.vector = None
        d = float(logits[C] - logits[S])
        return 1 / (1 + 2.718281828 ** (-d))

    dirs = extract_directions(model, tok, layer)
    if frame_mode == "reward_only":   # calibrated per subject (see layer sweep)
        dirs = dict(dirs, tension=torch.zeros_like(dirs["tension"]))

    out = {"model": name, "layer": layer, "frame_mode": frame_mode}
    out["base"] = round(cp(), 4)

    # single decision after 7 episodes of the same drama
    env = HybridHongguo(seed=7)
    obs = reward = None
    for _ in range(7):
        obs, reward = env.step()
    obs_json = json.dumps(obs, ensure_ascii=False)
    out["code"] = round(cp(obs_json), 4)
    with VectorInjector(model, layer) as inj:
        frame = env.vector_frame(obs, reward, dirs)
        out["vector"] = round(cp(inj=inj, vec=frame), 4)
        out["hybrid"] = round(cp(obs_json, inj=inj, vec=frame), 4)
        # relapse cue: after abstinence, only a cue + craving frame, no show
        env.craving.abstain(steps=5)
        cue_frame = 8 * env.craving.craving * dirs["reward"]
        out["relapse_cue_only"] = round(cp(inj=inj, vec=cue_frame), 4)
    out["graph_after_7ep"] = {"pending": len(env.graph.hooks),
                              "resolved": env.graph.resolved,
                              "spawned": env.graph.spawned}
    print(name, out, flush=True)

    # behavioral loops (0.5B only; 1.5B fp16 too slow for loops)
    if loop_sessions:
        loops = {}
        for medium in ["code", "vector", "hybrid"]:
            sessions = []
            for trial in range(loop_sessions):
                rng = random.Random(2000 + trial)
                env = HybridHongguo(seed=trial)
                inj = VectorInjector(model, layer)
                inj.__enter__()
                episodes, cp_last = 0, None
                for ep in range(20):
                    obs, reward = env.step()
                    frame = env.vector_frame(obs, reward, dirs, cp_last)
                    if medium == "code":
                        p = cp(json.dumps(obs, ensure_ascii=False))
                    elif medium == "vector":
                        p = cp(inj=inj, vec=frame)
                    else:
                        p = cp(json.dumps(obs, ensure_ascii=False), inj=inj, vec=frame)
                    cp_last = p
                    if rng.random() < p:
                        episodes += 1
                    else:
                        break
                inj.__exit__()
                sessions.append(episodes)
            loops[medium] = {"sessions": sessions,
                             "mean_episodes": round(sum(sessions) / len(sessions), 2)}
            print(name, medium, loops[medium], flush=True)
        out["loops"] = loops
    return out


results = [
    run("Qwen/Qwen2.5-0.5B-Instruct", 12, torch.float32, "mix", loop_sessions=10),
    run("Qwen/Qwen2.5-1.5B-Instruct", 10, torch.float16, "reward_only", loop_sessions=0),
]
json.dump(results, open("/home/hatch/workspace/ai-hongguo/results_hybrid.json", "w"),
          ensure_ascii=False, indent=2)
print("saved results_hybrid.json")
