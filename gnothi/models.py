"""gnothi-deepseek:解锁 loglikelihood 系任务的 DeepSeek 后端(见 notes/004)。

原理:chat 接口 + content logprobs(reasoning_effort=none),逐 token 对齐
continuation 求和;生成 token 偏离时从 top_logprobs 找回 continuation 的
下一 token(此时 greedy=False,但 logprob 仍按 continuation 计算)。
"""
import json
import logging
from typing import List, Tuple

import requests as http_requests
from tqdm import tqdm

from lm_eval.api.registry import register_model
from lm_eval.models.api_models import JsonChatStr
from lm_eval.models.openai_completions import OpenAIChatCompletion

eval_logger = logging.getLogger("lm_eval")

MAX_CONT_TOKENS = 32  # continuation 的 token 上限(v1 无本地分词器,见 notes/004 待研究项)


def _decode(token: dict) -> str:
    return bytes(token.get("bytes") or []).decode("utf-8", errors="replace")


@register_model("gnothi-deepseek")
class GnothiDeepSeek(OpenAIChatCompletion):
    """OpenAIChatCompletion 子类,仅重写 loglikelihood。

    generate_until 等其余行为完全继承父类(001 笔记已验证的路径)。
    """

    def __init__(
        self,
        base_url="https://api.deepseek.com/chat/completions",
        max_cont_tokens: int = MAX_CONT_TOKENS,
        mode: str = "fast",  # fast=截断式单请求; exact=逐 token 前缀走查
        **kwargs,
    ):
        super().__init__(base_url=base_url, **kwargs)
        self.max_cont_tokens = int(max_cont_tokens)
        self.mode = mode

    def loglikelihood(self, requests, disable_tqdm: bool = False, **kwargs):
        if self.mode == "exact":
            return self._loglikelihood_exact(requests, disable_tqdm=disable_tqdm)
        return self._loglikelihood_fast(requests, disable_tqdm=disable_tqdm)

    def _loglikelihood_fast(self, requests, disable_tqdm: bool = False):
        res: List[Tuple[float, bool]] = []
        for context, continuation in tqdm(
            [req.args for req in requests], disable=disable_tqdm
        ):
            if isinstance(context, JsonChatStr):
                messages = json.loads(context.prompt)
            else:
                messages = [{"role": "user", "content": context}]
            payload = {
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_cont_tokens,
                # 注意:不能传 temperature=0——DeepSeek 会返回退化 logprobs
                # (argmax 为 0.0,其余全为 -9999 哨兵值)。不传温度才是真实分布。
                "logprobs": True,
                "top_logprobs": 20,
                "reasoning_effort": "none",
            }
            try:
                r = http_requests.post(
                    self.base_url,
                    json=payload,
                    headers=self.header,
                    verify=self.verify_certificate,
                    timeout=120,
                )
                r.raise_for_status()
                content_lps = (
                    r.json()["choices"][0].get("logprobs", {}).get("content") or []
                )
            except Exception as e:
                eval_logger.error(f"gnothi-deepseek loglikelihood 请求失败: {e}")
                res.append((float("-inf"), False))
                continue

            acc = ""
            logp = 0.0
            greedy = True
            for tok in content_lps:
                tok_str = _decode(tok)
                if continuation.startswith(acc + tok_str):
                    acc += tok_str
                    logp += tok["logprob"]
                    if acc == continuation:
                        break
                    continue
                # 分歧点:取 continuation 下一 token 在该位置的概率后停止。
                # 分歧之后的 logprobs 条件在模型自己的生成路径上,与
                # continuation 无关,不能继续使用。
                greedy = False
                found = False
                rest = continuation[len(acc):]
                for alt in tok.get("top_logprobs") or []:
                    alt_str = _decode(alt)
                    if rest.startswith(alt_str):
                        logp += alt["logprob"]
                        acc += alt_str
                        found = True
                        break
                if not found:
                    logp = float("-inf")
                break
            if acc != continuation and logp != float("-inf"):
                # 模型生成提前结束且未覆盖 continuation
                logp = float("-inf")
                greedy = False
            res.append((logp, greedy))
        return res

    def _loglikelihood_exact(self, requests, disable_tqdm: bool = False):
        """逐 token 前缀走查,走 FIM/completions 端点(纯文本续写模式)。

        要求 context 为纯文本(apply_chat_template=False)。chat 端点已证伪:
        对话模式会"回答问题"而非续写文本,且预填 assistant 不生效。
        token 边界由 API 返回的 token 字符串自适应对齐(取能延续
        continuation 的最长匹配)。
        """
        res: List[Tuple[float, bool]] = []
        for context, continuation in tqdm(
            [req.args for req in requests], disable=disable_tqdm
        ):
            prefix = ""
            logp = 0.0
            greedy = True
            done = False
            for _ in range(200):  # 每个 token 至少消耗 1 字节,上限防死循环
                remaining = continuation[len(prefix):]
                if not remaining:
                    done = True
                    break
                payload = {
                    "model": self.model,
                    "prompt": context + prefix,
                    "max_tokens": 1,
                    "logprobs": 20,  # completions 端点:整数 top-N(布尔值会 400)
                }
                try:
                    r = http_requests.post(
                        "https://api.deepseek.com/beta/completions",
                        json=payload,
                        headers=self.header,
                        verify=self.verify_certificate,
                        timeout=120,
                    )
                    r.raise_for_status()
                    lp = r.json()["choices"][0].get("logprobs") or {}
                    toks = lp.get("tokens") or []
                    vals = lp.get("token_logprobs") or []
                    tops = lp.get("top_logprobs") or []
                    if not toks:
                        # 模型停止生成,没有可用的下一个 token
                        logp = float("-inf")
                        greedy = False
                        break
                    gen = toks[-1]
                    gen_logp = vals[-1]
                    cands = tops[-1] if tops and tops[-1] else {}
                except Exception as e:
                    eval_logger.error(f"gnothi-deepseek exact walk 请求失败: {e}")
                    logp = float("-inf")
                    greedy = False
                    break

                argmax_tok = max(cands.items(), key=lambda kv: kv[1])[0] if cands else None
                if remaining.startswith(gen):
                    tok_str, tok_logp = gen, gen_logp
                else:
                    best = None
                    for tok, v in cands.items():
                        if remaining.startswith(tok) and (
                            best is None or len(tok) > len(best[0])
                        ):
                            best = (tok, v)
                    if best is None:
                        logp = float("-inf")
                        greedy = False
                        break
                    tok_str, tok_logp = best
                # greedy 语义:每一步模型按 argmax 生成是否恰好是 continuation 的
                # 下一 token(温度默认 1,生成 token 是采样结果,不能当贪心用)
                if argmax_tok != tok_str:
                    greedy = False

                prefix += tok_str
                logp += tok_logp

            if not done or logp == float("-inf"):
                # 混合回退:走查失败时用单请求截断式打分(completions 端点)
                fb_logp, fb_greedy = self._fast_completions_score(context, continuation)
                res.append((fb_logp, fb_greedy))
            else:
                res.append((logp, greedy))
        return res

    def _fast_completions_score(self, context: str, continuation: str):
        """单请求截断式打分(completions 端点版):模型自由生成 max_cont_tokens
        个 token,沿生成路径走查 continuation,首个分歧点取真 token 概率后停止。
        与 chat 版 fast 模式同语义,适用于纯文本 context。"""
        payload = {
            "model": self.model,
            "prompt": context,
            "max_tokens": self.max_cont_tokens,
            "logprobs": 20,
        }
        try:
            r = http_requests.post(
                "https://api.deepseek.com/beta/completions",
                json=payload,
                headers=self.header,
                verify=self.verify_certificate,
                timeout=120,
            )
            r.raise_for_status()
            lp = r.json()["choices"][0].get("logprobs") or {}
            toks = lp.get("tokens") or []
            vals = lp.get("token_logprobs") or []
            tops = lp.get("top_logprobs") or []
        except Exception as e:
            eval_logger.error(f"fast-completions 打分请求失败: {e}")
            return float("-inf"), False

        acc = ""
        logp = 0.0
        greedy = True
        for i, tok in enumerate(toks):
            if continuation.startswith(acc + tok):
                acc += tok
                logp += vals[i]
                if acc == continuation:
                    return logp, greedy
                continue
            greedy = False
            rest = continuation[len(acc):]
            cands = tops[i] if i < len(tops) and tops[i] else {}
            best = None
            for t, v in cands.items():
                if rest.startswith(t) and (best is None or len(t) > len(best[0])):
                    best = (t, v)
            if best is None:
                return float("-inf"), False
            return logp + best[1], False
        return float("-inf"), False
