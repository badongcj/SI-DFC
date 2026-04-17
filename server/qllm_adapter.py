from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class BackendConfig:
    type: str = "simulator"


class BaseBackend:
    """推理后端接口。"""

    async def estimate_input_tokens(self, prompt: str) -> int:
        raise NotImplementedError

    async def close(self) -> None:
        return None


class SimulatorBackend(BaseBackend):
    """轻量可复现的 token 数估计。

    对中文字符、英文词和标点采用不同权重，较 len(prompt)//4 更接近真实 tokenizer 的量级。
    """

    _re_cjk = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
    _re_word = re.compile(r"[A-Za-z0-9_]+")
    _re_punct = re.compile(r"[^\w\s]")

    async def estimate_input_tokens(self, prompt: str) -> int:
        if not prompt:
            return 0
        cjk = len(self._re_cjk.findall(prompt))
        words = len(self._re_word.findall(prompt))
        punct = len(self._re_punct.findall(prompt))
        other = max(0, len(prompt) - cjk)
        est = 1.10 * cjk + 0.85 * words + 0.18 * punct + 0.10 * other
        return max(1, int(round(est)))


class HuggingFaceBackend(BaseBackend):
    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._tok = None

    async def estimate_input_tokens(self, prompt: str) -> int:
        try:
            from transformers import AutoTokenizer
        except Exception as e:
            raise RuntimeError("transformers 未安装，无法使用 HuggingFaceBackend") from e
        if self._tok is None:
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
        return int(len(self._tok.encode(prompt)))

    async def close(self) -> None:
        return None


def build_backend(cfg: Dict[str, Any]) -> BaseBackend:
    backend = cfg.get("backend", {})
    t = str(backend.get("type", "simulator")).lower()
    if t == "simulator":
        return SimulatorBackend()
    if t == "huggingface":
        model_name = str(backend.get("model_name", "gpt2"))
        device = str(backend.get("device", "cpu"))
        return HuggingFaceBackend(model_name=model_name, device=device)
    raise ValueError(f"Unknown backend type: {t}")
