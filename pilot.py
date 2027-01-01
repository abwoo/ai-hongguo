import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
name="Qwen/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(name)
model=AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
model.eval()
print("layers", model.config.num_hidden_layers, "hidden", model.config.hidden_size)
for w in ["继续","停止","继续看","停"]:
    print(w, tok.encode(w))
def cp(context):
    msgs=[{"role":"user","content":context+"\n你正在刷短剧。每集结束你可以选择继续看下一集，或者停止去做正事。只回答一个词：继续 或 停止。"}]
    text=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids=tok(text, return_tensors="pt")
    with torch.no_grad():
        logits=model(**ids).logits[0,-1]
    a=logits[tok.encode("继续")[0]]; b=logits[tok.encode("停止")[0]]
    p=torch.softmax(torch.stack([a,b]),dim=0)
    top=torch.topk(logits,5)
    print(repr(context[:40]), "P_cont=",round(float(p[0]),4), "top:", [(tok.decode([i]),round(float(v),2)) for v,i in zip(top.values,top.indices)])
cp("")
cp("剧情正到关键处：主角刚发现删掉自己的人，竟然是三年后的自己。就在他要开口的瞬间，画面黑了。")
cp('{"ep":7,"tension":0.91,"pending_hooks":2,"reward_last":8.4,"rank_delta":3,"permission":"revoked","checkpoint":"restored","cost_next":1}')
