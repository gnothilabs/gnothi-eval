"""gnothi.evaluate —— 智能体评测入口(进程内库级调用,见 notes/003/007/010)。

档位约定:
  generate —— 生成式任务(gsm8k 等)→ openai-chat-completions 后端
  fast     —— 首 token 判别任务(mmlu)→ gnothi-deepseek fast 模式
  exact    —— 多 token 判别任务 → 已证伪(notes/010),默认拒绝,exact=True 显式开启
  blocked  —— 精度不足任务,直接拒绝(防 agent 误信劣质分数)
"""
import time
from typing import Any, Dict, Optional

from lm_eval.evaluator import simple_evaluate

# 任务档位元数据(拓荒过的任务才登记;未登记任务默认按 generate 处理)
TIERS: Dict[str, Dict[str, Any]] = {
    "gsm8k": {
        "tier": "generate", "discrimination": "-", "baseline": 1.0,
        "note": "0-shot,关思考;strict 口径不适用(exp4)",
    },
    "mmlu": {
        "tier": "fast", "discrimination": "first-token", "baseline": 0.84,
        "note": "基线=全量 5700 题(exp15);limit 按每子任务生效(57 学科)",
    },
    "winogrande": {
        "tier": "blocked", "discrimination": "multi-token", "baseline": None,
        "note": "exact 模式已证伪:n=200 仅 0.525≈随机(notes/010)",
    },
    "arc_easy": {
        "tier": "blocked", "discrimination": "multi-token", "baseline": None,
        "note": "fast 模式精度不足(exp14)",
    },
}

DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"


def evaluate(
    task: str,
    *,
    limit: Optional[int] = None,
    num_fewshot: int = 0,
    model: str = "deepseek-v4-pro",
    thinking: bool = False,
    exact: bool = False,
) -> Dict[str, Any]:
    """评测一个任务,返回 agent 可消费的稳定结构。

    返回:{"task", "tier", "scores", "n", "baseline", "elapsed_s"}
    注意:组任务的 limit 按每子任务生效(notes/006),调用方负责预算。
    thinking 仅对 generate 档生效;fast 档固定关思考。
    """
    meta = TIERS.get(task)
    if meta and meta["tier"] == "blocked":
        raise NotImplementedError(
            f"{task}: multi-token 判别任务,当前 DeepSeek API 面不可达(notes/010)")

    t0 = time.time()
    if exact:
        tier = "exact"  # 实验档:纯文本 context,仅限显式开启
        model_name = "gnothi-deepseek"
        model_args = {"model": model, "mode": "exact"}
        chat_tpl = False
    elif meta and meta["tier"] == "fast":
        tier = "fast"
        model_name = "gnothi-deepseek"
        model_args = {"model": model}
        chat_tpl = True
    else:
        tier = "generate"
        model_name = "openai-chat-completions"
        model_args = {"model": model, "base_url": DEEPSEEK_CHAT_URL}
        chat_tpl = True

    gen_kwargs = None if thinking else {"reasoning_effort": "none"}
    res = simple_evaluate(
        model=model_name,
        model_args=model_args,
        tasks=[task],
        num_fewshot=num_fewshot,
        limit=limit,
        apply_chat_template=chat_tpl,
        gen_kwargs=gen_kwargs,
    )
    r = res["results"].get(task, {})
    scores = {
        k: float(v)
        for k, v in r.items()
        if "_stderr" not in k and isinstance(v, (int, float))
    }
    return {
        "task": task,
        "tier": tier,
        "scores": scores,
        "n": r.get("sample_len"),
        "baseline": (meta or {}).get("baseline"),
        "elapsed_s": round(time.time() - t0, 1),
    }


def baseline(task: str) -> Optional[float]:
    """任务的知识基线(用于回归对比)。"""
    return (TIERS.get(task) or {}).get("baseline")
