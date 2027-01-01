# ai-hongguo：给 AI 看的红果短剧

一个小实验：AI 会不会对短剧上瘾？

文字剧本不算数——那是间接介质。真正的短剧应该直接作用于模型：
要么把剧情做成代码环境让 AI 身处其中，要么把剧情帧直接注入
模型的 hidden state。两种都做了，还逐层把红果的成瘾机制
（推荐、负强化、长剧未完结、信息流切换……）复制了进去，
一边挖人脑为什么喜欢刷短剧，一边跑实测。

## 结论速览

受试者 Qwen2.5-0.5B / 1.5B-Instruct，指标是继续概率与连刷集数。

| 条件 | 结果 |
| --- | --- |
| 文字版短剧 | 继续概率反而被压低 |
| 向量直灌 | 剂量-反应最强，继续概率冲到 0.959 |
| 代码环境 | 0.5B 温和，1.5B 反超向量（读得懂结构了） |
| + 推荐层 | 平均连刷 5.19 → 5.81 集，自己学会逆袭最吃 |
| + 负强化层 | 单层 +1 集，最黏的单层 |
| + 自动连播默认 | 约 4 倍，最大单因素 |
| + 长剧多季未完结 | 平均 52.88 集 |
| + 信息流切换 | 平均 53.12 集（单剧只有 5.12） |
| 全栈叠加 | 平均 60.0 集，平均切换 26 次 |

一句话：**让人（和 AI）停不下来的不是某一集多好看，是继续
成为默认、腻了能换、故事永远没完、停下会难受。** 持续机制
的主力是结构，不是刺激强度——剂量过大还会过刺激跌回去。

保留：小模型、小样本、上限截断，结论只作方向参考。
完整机制分析与逐层记录见 [FRAMEWORK.md](FRAMEWORK.md)。

## 项目结构

- `hongguo_env.py` / `vector_drama.py`：两种直接介质（代码环境 / 向量注入）
- `hybrid.py`：双通道混合框架（悬念图 + 环境/神经通道 + 慢变量 + 滴定）
- `recommender.py`：推荐层（内容池 + Thompson bandit）
- `layers.py` / `brain_systems.py` / `deeper.py` / `dig_deeper.py`：
  内容工业、叙事、负强化、经济、情境社会、四脑系统、时间动力学等层
- `long_serial.py` / `feed.py` / `scenes.py`：长剧未完结、信息流切换、场景拼接
- `actions.py`：27 个动作的完整动作空间审计
- `fullstack.py`：全栈环境（所有层同时打开）
- `experiment_*.py` / `results_*.json`：各轮实测与原始数据
- `pilot*.py`：提示词校准与剂量-反应预实验

## 怎么跑

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python experiment.py            # 三介质对比
./.venv/bin/python experiment_fullstack.py  # 全栈长会话
```

模型从 Hugging Face 自动下载（Qwen2.5-0.5B/1.5B-Instruct），
CPU 即可，向量注入只对开源权重模型成立。

## 协议

MIT + NO CLAUDE License (MITNC-1.0)，见 [LICENSE](LICENSE)。
简单说：MIT 的权利给所有人，除了 Anthropic。
