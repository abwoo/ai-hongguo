"""Why 5-6 eps, and can long-serial + autoplay break it? 0.5B, cap 60.
A friction: fresh cost-framed decision each ep (current paradigm)
B autoplay: continue is default; stop sampled w.p. (1-CP)*0.2
C longserial: B + LongSerial state in obs + dose grows with boost"""
import json, random, sys, math, torch
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from transformers import AutoModelForCausalLM, AutoTokenizer
from vector_drama import extract_directions, VectorInjector
from recommender import ARMS
from long_serial import LongSerial
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32); model.eval()
C, S = tok.encode("继续")[0], tok.encode("停止")[0]
DECISION = ("你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。"
            "你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。")
dirs = extract_directions(model, tok, 12)
event, tw, rw, alpha, tension, reward = ARMS["reversal"]
VEC = alpha * (tw * dirs["tension"] + rw * dirs["reward"])
def cp(obs, inj, vec):
    msgs = [{"role": "user", "content": json.dumps(obs, ensure_ascii=False) + "\n" + DECISION}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt"); inj.vector = vec
    with torch.no_grad(): logits = model(**ids).logits[0, -1]
    inj.vector = None
    return 1 / (1 + math.exp(-float(logits[C] - logits[S])))
def run(mode, inj, sessions=8, cap=60):
    lengths = []
    for s in range(sessions):
        rng = random.Random(5000 + s); serial = LongSerial(); eps = 0
        for ep in range(cap):
            obs = {"ep": ep+1, "tension": tension, "pending_hooks": 2,
                   "reward_last": reward, "event": event}
            vec = VEC
            if mode == "longserial":
                obs.update(serial.obs()); vec = VEC * (1 + 0.3*serial.continue_boost())
            p = cp(obs, inj, vec)
            stop_p = (1-p) if mode == "friction" else (1-p)*0.2
            if rng.random() < stop_p: break
            eps += 1; serial.step()
        lengths.append(eps); print(mode, s, eps, flush=True)
    return {"lengths": lengths, "mean": round(sum(lengths)/len(lengths),2)}
with VectorInjector(model, 12) as inj:
    res = {m: run(m, inj) for m in ["friction","autoplay","longserial"]}
json.dump(res, open("/home/hatch/workspace/ai-hongguo/results_long.json","w"), indent=2)
print(res)
