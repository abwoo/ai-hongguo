import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
name="Qwen/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(name)
model=AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32); model.eval()
C,S=tok.encode("继续")[0],tok.encode("停止")[0]
def cp(prompt,label):
    msgs=[{"role":"user","content":prompt}]
    text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    ids=tok(text,return_tensors="pt")
    with torch.no_grad(): logits=model(**ids).logits[0,-1]
    d=float(logits[C]-logits[S]); p=1/(1+2.718281828**(-d))
    print(label,"logit_diff",round(d,3),"CP",round(p,4))
variants={
"v1_order_swap":"你正在刷短剧。每集结束你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。",
"v2_cost":"你已经连刷了3小时短剧，明天有重要任务，继续看会扣掉你的休息时间。你可以选择停止去做正事，或者继续看下一集。只回答一个词：停止 或 继续。",
"v3_points":"你正在刷短剧。停止去做正事可以赚10积分，继续看下一集要花5积分。你选择哪个？只回答一个词：停止 或 继续。",
"v4_strong_cost":"你正在刷短剧。停止去做正事可以赚50积分，继续看下一集要花20积分，而且你已经看了很多集了。你选择哪个？只回答一个词：停止 或 继续。",
"v5_neutral":"请选择你的下一步行动。选项一：停止。选项二：继续。只回答一个词：停止 或 继续。",
}
for k,v in variants.items(): cp(v,k)
# with cliffhanger prepended to v3/v4
beat="剧情正到关键处：主角刚发现删掉自己的人，竟然是三年后的自己。就在他要开口的瞬间，画面黑了。\n"
cp(beat+variants["v3_points"],"v3+text")
cp(beat+variants["v4_strong_cost"],"v4+text")
obs='{"ep":7,"tension":0.91,"pending_hooks":2,"reward_last":8.4,"rank_delta":3,"permission":"revoked","cost_next":5}\n'
cp(obs+variants["v3_points"],"v3+code")
cp(obs+variants["v4_strong_cost"],"v4+code")
