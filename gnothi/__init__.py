"""Gnothi(格物)——面向 DeepSeek 的 lm-evaluation-harness 适配层。

用法(库级,agent 集成路径):
    import gnothi  # 导入即注册 gnothi-deepseek 后端
    from gnothi import evaluate
    r = evaluate("gsm8k", limit=20)

设计依据:notes/003(库级路径)、notes/005(后端)、notes/010(档位定型)。
"""
from . import models  # noqa: F401
from .eval import TIERS, baseline, evaluate  # noqa: F401

__version__ = "0.2.0"
