# gnothi —— 评测内核包(格物)

面向智能体的 DeepSeek 评测内核。导入即注册 `gnothi-deepseek` 后端,`evaluate()` 是唯一推荐入口。

## 快速使用

```python
import sys
sys.path.insert(0, "…/gnothi-autoresearch")  # 正式发布后改为 pip 安装
from gnothi import evaluate, baseline

r = evaluate("gsm8k", limit=20)      # generate 档,自动关思考
r = evaluate("mmlu", limit=2)        # fast 档,limit 按每子任务生效(57×2=114 题)
evaluate("winogrande")               # NotImplementedError:multi-token 判别已证伪
baseline("mmlu")                     # 0.84,回归对比基准
```

返回结构:`{"task", "tier", "scores", "n", "baseline", "elapsed_s"}`。

## 三档模式

| 档位 | 适用 | 后端 | 状态 |
|---|---|---|---|
| generate | 生成式任务(gsm8k) | openai-chat-completions | ✅ 生产 |
| fast | 首 token 判别(mmlu,基线 0.84) | gnothi-deepseek(截断式) | ✅ 生产 |
| exact | 多 token 判别(winogrande) | gnothi-deepseek(前缀走查) | ❌ 已证伪,默认拒绝 |

## 已知边界(必须读)

- **top_logprobs=20 硬上限**:多 token 判别任务 29% 选项对无法打分(notes/009)。
- **组任务 limit 语义**:总样本 = limit × 子任务数(notes/006),先算预算再跑。
- **temperature=0 退化**:DeepSeek 在 temp=0 时返回退化 logprobs(0.0/-9999),本包绝不传 temp=0。
- **验证规范**:接近随机区间的模式验证 n≥200 起步(notes/010 教训)。
- 成本模型:总请求 ≈ n×选项数×(1 或 continuation token 数);输入 3 元/M、输出 6 元/M。

## 研究笔记索引

001 链路与参数通道 · 002 few-shot 机理 · 003 库级路径 · 004 logprobs 解锁 ·
005 后端实现札记 · 006 mmlu 基线 · 007 fast 边界 · 008 FIM 端点 · 009 天花板 · 010 证伪收口
