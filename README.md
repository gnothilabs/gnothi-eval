<div align="center">

<img src="assets/gnothi-mark.svg" width="96" alt="格网之眼 · Gnothi">

# gnothi-eval · 格物评测内核

**格尽万物,终识自己** — *Know the world. Know thyself.*

面向智能体的 DeepSeek 评测内核。
基于 [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness),
内置 `gnothi-deepseek` 后端(content logprobs 解锁 loglikelihood 系任务),三档模式自动选档。

</div>

## 安装

```bash
pip install -e ".[dev]"   # 或 pip install gnothi-eval(发布后)
export OPENAI_API_KEY=$DEEPSEEK_API_KEY
```

## 快速使用

```python
from gnothi import evaluate, baseline

r = evaluate("gsm8k", limit=20)     # generate 档,自动关思考
r = evaluate("mmlu", limit=2)       # fast 档;组任务 limit 按每子任务生效
evaluate("winogrande")              # NotImplementedError:多 token 判别已证伪
baseline("mmlu")                    # 0.84,回归对比基准
```

## 三档模式

| 档位 | 适用 | 后端 | 状态 |
|---|---|---|---|
| generate | 生成式任务(gsm8k) | openai-chat-completions | ✅ 生产 |
| fast | 首 token 判别(mmlu) | gnothi-deepseek 截断式 | ✅ 生产 |
| exact | 多 token 判别(winogrande) | gnothi-deepseek 前缀走查 | ❌ 已证伪,默认拒绝 |

## 实测基线

| 任务 | 分数 | 规模 | 出处 |
|---|---|---|---|
| mmlu | **0.84** | 5700 题全量 | exp15 |
| gsm8k | **1.0** | 0-shot 灵活提取 | exp4/exp7 |

## 已知边界

- `top_logprobs=20` 是 DeepSeek API 硬上限,多 token 判别任务约 29% 选项对无法打分
- DeepSeek 在 `temperature=0` 时返回退化 logprobs(0.0/-9999 哨兵),本包绝不传 temp=0
- 组任务 `limit` 按**每子任务**生效:总样本 = limit × 子任务数,先算预算再跑
- 接近随机区间的模式验证需 n≥200(50 题样本曾两次给出假阳性)

完整研究记录(22 个实验、10 篇笔记)见 gnothi-autoresearch 工作区,将随项目公开。

## 品牌

格物(Gewu),出自《大学》:"致知在格物"。Gnothi,出自德尔斐神庙:"Gnothi seauton"。
官网 [gnothi.cn](https://gnothi.cn) · 国际站 [gnothione.com](https://gnothione.com) · 品牌手册见 gnothi-brand 工作区。

## License

MIT
