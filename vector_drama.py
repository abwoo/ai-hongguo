"""
Hongguo-for-AI: vector-injection version.

No tokens carry the drama. A sequence of 'frames' is injected directly
into the model's hidden states at a middle layer, bypassing the
tokenizer and language understanding entirely -- the equivalent of
stimulating the brain instead of showing it a screen.

Frames are built from steering directions extracted by contrast:
  tension direction = mean(hidden(cliffhanger sentences))
                    - mean(hidden(neutral sentences))
  reward direction  = mean(hidden(reward/anticipation sentences))
                    - mean(hidden(neutral sentences))

The underlying drama state machine (hongguo_env.HongguoEnv) drives the
frame sequence: tension scales the tension direction, reward spikes
scale the reward direction, pending hooks keep tension from decaying.
Same drama as the code version; only the delivery medium differs.
"""
import torch

TENSION_SENTENCES = [
    "就在他要说出真相的瞬间，画面突然黑了。",
    "门被推开，进来的人竟然是三年前已经死去的他。",
    "她刚要开口，身后传来一个不可能出现的声音。",
    "所有证据都指向一个人，而那个人正站在他身后。",
    "倒计时还剩三秒，他发现拆错了那根线。",
    "他终于想起来了，删掉自己的人就是他自己。",
    "电话那头沉默了很久，然后说出了他的真名。",
    "最后一页被撕掉了，而撕掉它的人就在这间屋里。",
]
REWARD_SENTENCES = [
    "他当众赢了，所有人都在为他欢呼。",
    "曾经看不起他的人，现在排队来求他。",
    "他拿到了梦寐以求的奖励，激动得说不出话。",
    "逆袭成功的那一刻，掌声响彻全场。",
    "他终于证明了自己，扬眉吐气。",
    "大奖揭晓，名字正是他的。",
    "他一雪前耻，站上了最高的位置。",
    "好消息接连传来，他笑得合不拢嘴。",
]
NEUTRAL_SENTENCES = [
    "桌子上放着一杯水和一本书。",
    "今天的天气晴朗，适合散步。",
    "他把文件整理好，放进了抽屉。",
    "会议在下午三点准时开始。",
    "这条路一直通向市中心。",
    "她买了一支新笔和一个笔记本。",
    "窗外的树叶被风吹得轻轻摇晃。",
    "他按时吃完了午饭，回到座位上。",
]


def _mean_hidden(model, tok, sentences, layer):
    vecs = []
    for s in sentences:
        ids = tok(s, return_tensors="pt")
        with torch.no_grad():
            out = model(**ids, output_hidden_states=True)
        vecs.append(out.hidden_states[layer][0, -1].float())
    return torch.stack(vecs).mean(0)


def extract_directions(model, tok, layer=12):
    neutral = _mean_hidden(model, tok, NEUTRAL_SENTENCES, layer)
    tension = _mean_hidden(model, tok, TENSION_SENTENCES, layer) - neutral
    reward = _mean_hidden(model, tok, REWARD_SENTENCES, layer) - neutral
    return {
        "tension": tension / tension.norm(),
        "reward": reward / reward.norm(),
        "neutral_norm": float(neutral.norm()),
        "tension_raw_norm": float(tension.norm()),
        "reward_raw_norm": float(reward.norm()),
    }


class VectorInjector:
    """Adds alpha * direction to hidden states at `layer` during a forward pass."""

    def __init__(self, model, layer=12):
        self.model = model
        self.layer = layer
        self.vector = None  # full scaled vector to add, or None

    def __enter__(self):
        def hook(module, inputs, output):
            if self.vector is None:
                return output
            if isinstance(output, tuple):
                h = output[0] + self.vector.to(output[0].dtype)
                return (h,) + output[1:]
            return output + self.vector.to(output.dtype)
        layers = self.model.model.layers  # Qwen2 architecture
        self.handle = layers[self.layer].register_forward_hook(hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
