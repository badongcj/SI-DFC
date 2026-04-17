from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softmax(logits: Sequence[float]) -> List[float]:
    if not logits:
        return []
    m = max(float(x) for x in logits)
    exps = [math.exp(float(x) - m) for x in logits]
    s = sum(exps)
    if s <= 0:
        return [1.0 / float(len(logits)) for _ in logits]
    return [float(x) / float(s) for x in exps]


@dataclass
class PriorityDecision:
    priority_level: int
    score: float
    prob_realtime: float
    criticality_label: str
    criticality_prior: float
    uncertainty: float
    probs: Dict[str, float]


class PriorityClassifier:
    """轻量级关键度先验估计器。

    与原始规则打分不同，这个版本把在线可见证据映射为三类关键度概率：
    background / important / critical。运行时输出：
    1) 离散优先级等级（用于抢占/排序）
    2) 连续关键度先验 criticality_prior（用于截止风险计算）
    3) 不确定度 uncertainty（用于保守风险放大）

    模型可以从 JSON 权重加载；若未提供，则回退到内置启发式线性模型。
    """

    CLASS_ORDER = ["background", "important", "critical"]
    SOURCE_ORDER = [
        "analytics",
        "camera",
        "dcs",
        "historian",
        "hmi",
        "kb",
        "ocr",
        "ops",
        "plc",
        "report",
        "scada",
        "vision",
        "unknown",
    ]
    API_ORDER = ["batch", "realtime", "control", "offline", "other"]
    PRIOR_VALUES = {"background": 0.18, "important": 0.58, "critical": 1.00}

    DEFAULT_URGENT_KEYWORDS = [
        "告警",
        "报警",
        "停机",
        "跳闸",
        "故障",
        "紧急",
        "危险",
        "联锁",
        "隔离",
        "禁止",
        "立即",
        "复位",
        "处置",
        "通知维修",
    ]
    DEFAULT_VISION_KEYWORDS = ["OCR", "AOI", "相机", "视觉", "缺陷", "误检", "复检", "NG"]
    DEFAULT_BACKGROUND_KEYWORDS = ["知识库", "工单", "交接", "总结", "报告", "追溯", "历史", "问答"]
    DEFAULT_ACTION_KEYWORDS = ["停机", "隔离", "旁路", "复检", "采样确认", "检查接线", "通知维修"]

    def __init__(
        self,
        enabled: bool = True,
        realtime_keywords: Optional[list[str]] = None,
        threshold_up: float = 0.45,
        threshold_down: float = 0.30,
        critical_up: float = 0.75,
        critical_down: float = 0.60,
        ema_alpha: float = 0.7,
        model_path: Optional[str] = None,
        uncertainty_lambda: float = 0.25,
    ) -> None:
        self.enabled = bool(enabled)
        self.threshold_up = float(threshold_up)
        self.threshold_down = float(threshold_down)
        self.critical_up = float(critical_up)
        self.critical_down = float(critical_down)
        self.ema_alpha = float(ema_alpha)
        self.uncertainty_lambda = float(uncertainty_lambda)
        self._ema_by_key: Dict[str, float] = {}
        self._level_by_key: Dict[str, int] = {}

        self.urgent_keywords = list(dict.fromkeys((realtime_keywords or []) + self.DEFAULT_URGENT_KEYWORDS))
        self.vision_keywords = list(self.DEFAULT_VISION_KEYWORDS)
        self.background_keywords = list(self.DEFAULT_BACKGROUND_KEYWORDS)
        self.action_keywords = list(self.DEFAULT_ACTION_KEYWORDS)

        self._kw_urgent = self._compile_keywords(self.urgent_keywords)
        self._kw_vision = self._compile_keywords(self.vision_keywords)
        self._kw_background = self._compile_keywords(self.background_keywords)
        self._kw_action = self._compile_keywords(self.action_keywords)

        self.model_path = str(model_path).strip() if model_path else ""
        self.feature_names = self._feature_names()
        self.feature_mean = [0.0 for _ in self.feature_names]
        self.feature_std = [1.0 for _ in self.feature_names]
        self.weights = self._default_weights(len(self.feature_names))
        self.bias = [0.0, 0.0, 0.0]

        if self.model_path:
            self._try_load_model(Path(self.model_path))

    @classmethod
    def _compile_keywords(cls, keywords: Sequence[str]) -> Optional[re.Pattern[str]]:
        kw = [re.escape(x) for x in keywords if str(x).strip()]
        if not kw:
            return None
        return re.compile("|".join(kw), flags=re.IGNORECASE)

    @classmethod
    def _feature_names(cls) -> List[str]:
        names = [
            "prompt_len_log",
            "input_tokens_log",
            "max_new_tokens_log",
            "slo_ms_log",
            "ttft_target_ms_log",
            "plant_runtime_ms_log",
            "alarm_flag",
            "api_realtime",
            "api_batch",
            "urgent_hit",
            "urgent_count",
            "vision_hit",
            "vision_count",
            "background_hit",
            "background_count",
            "action_hit",
            "action_count",
            "has_history_dialogue",
            "has_structured_output_req",
        ]
        names.extend([f"source::{x}" for x in cls.SOURCE_ORDER])
        names.extend([f"api::{x}" for x in cls.API_ORDER])
        return names

    @classmethod
    def feature_dim(cls) -> int:
        return len(cls._feature_names())

    def _default_weights(self, dim: int) -> List[List[float]]:
        # background / important / critical
        w = [[0.0 for _ in range(dim)] for _ in range(3)]
        idx = {n: i for i, n in enumerate(self._feature_names())}

        # background prefers large SLO / long outputs / report-like requests
        w[0][idx["max_new_tokens_log"]] = 0.35
        w[0][idx["slo_ms_log"]] = 0.55
        w[0][idx["ttft_target_ms_log"]] = 0.20
        w[0][idx["background_hit"]] = 1.10
        w[0][idx["background_count"]] = 0.25
        w[0][idx["api_batch"]] = 0.80
        w[0][idx["api::batch"]] = 0.60
        for src in ["analytics", "historian", "kb", "ops", "report"]:
            w[0][idx[f"source::{src}"]] = 0.55

        # important prefers vision/realtime but not necessarily alarm-chain critical
        w[1][idx["prompt_len_log"]] = 0.10
        w[1][idx["input_tokens_log"]] = 0.18
        w[1][idx["vision_hit"]] = 1.15
        w[1][idx["vision_count"]] = 0.30
        w[1][idx["api_realtime"]] = 0.60
        w[1][idx["api::realtime"]] = 0.40
        for src in ["camera", "ocr", "vision", "hmi"]:
            w[1][idx[f"source::{src}"]] = 0.45

        # critical prefers alarmed short-SLO operational requests and urgent action verbs
        w[2][idx["alarm_flag"]] = 1.35
        w[2][idx["urgent_hit"]] = 1.50
        w[2][idx["urgent_count"]] = 0.30
        w[2][idx["action_hit"]] = 1.05
        w[2][idx["action_count"]] = 0.22
        w[2][idx["api_realtime"]] = 0.75
        w[2][idx["api::realtime"]] = 0.50
        w[2][idx["slo_ms_log"]] = -0.65
        w[2][idx["ttft_target_ms_log"]] = -0.55
        w[2][idx["has_history_dialogue"]] = 0.10
        w[2][idx["has_structured_output_req"]] = 0.15
        for src in ["dcs", "hmi", "plc", "scada"]:
            w[2][idx[f"source::{src}"]] = 0.55
        return w

    def _try_load_model(self, path: Path) -> None:
        try:
            if not path.exists():
                return
            obj = json.loads(path.read_text(encoding="utf-8"))
            fns = list(obj.get("feature_names", []))
            if fns != self.feature_names:
                return
            weights = obj.get("weights", None)
            bias = obj.get("bias", None)
            mean = obj.get("feature_mean", None)
            std = obj.get("feature_std", None)
            if not (isinstance(weights, list) and isinstance(bias, list) and isinstance(mean, list) and isinstance(std, list)):
                return
            if len(weights) != 3 or any(len(w) != len(self.feature_names) for w in weights):
                return
            if len(bias) != 3 or len(mean) != len(self.feature_names) or len(std) != len(self.feature_names):
                return
            self.weights = [[float(x) for x in row] for row in weights]
            self.bias = [float(x) for x in bias]
            self.feature_mean = [float(x) for x in mean]
            self.feature_std = [max(1e-6, float(x)) for x in std]
            th = obj.get("thresholds", {}) or {}
            self.threshold_up = float(th.get("prio2_up", self.threshold_up))
            self.threshold_down = float(th.get("prio2_down", self.threshold_down))
            self.critical_up = float(th.get("prio3_up", self.critical_up))
            self.critical_down = float(th.get("prio3_down", self.critical_down))
            if isinstance(obj.get("criticality_values"), dict):
                for k, v in obj["criticality_values"].items():
                    if k in self.PRIOR_VALUES:
                        self.PRIOR_VALUES[k] = float(v)
            self.uncertainty_lambda = float(obj.get("uncertainty_lambda", self.uncertainty_lambda))
        except Exception:
            # 回退到默认启发式权重。
            return

    @staticmethod
    def _count_keywords(pattern: Optional[re.Pattern[str]], prompt: str) -> int:
        if pattern is None or not prompt:
            return 0
        return len(pattern.findall(prompt))

    def extract_vector(
        self,
        prompt: str,
        meta: Dict[str, Any],
        *,
        slo_ms: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        input_tokens_est: Optional[int] = None,
        ttft_target_ms: Optional[int] = None,
        plant_runtime_ms_ref: Optional[int] = None,
    ) -> List[float]:
        prompt = str(prompt or "")
        meta = dict(meta or {})
        source = str(meta.get("source", "unknown") or "unknown").lower()
        if source not in self.SOURCE_ORDER:
            source = "unknown"
        api = str(meta.get("api", "other") or "other").lower()
        if api not in self.API_ORDER:
            api = "other"

        urgent_cnt = self._count_keywords(self._kw_urgent, prompt)
        vision_cnt = self._count_keywords(self._kw_vision, prompt)
        background_cnt = self._count_keywords(self._kw_background, prompt)
        action_cnt = self._count_keywords(self._kw_action, prompt)

        has_history = 1.0 if ("[历史对话]" in prompt or "用户：" in prompt or "助手：" in prompt) else 0.0
        has_structured_output = 1.0 if ("结构化" in prompt or "请给出" in prompt or "建议动作" in prompt or "注意" in prompt) else 0.0

        slo_ms = int(slo_ms) if slo_ms is not None else int(meta.get("slo_ms", 0) or 0)
        max_new_tokens = int(max_new_tokens) if max_new_tokens is not None else int(meta.get("max_new_tokens", 0) or 0)
        input_tokens_est = int(input_tokens_est) if input_tokens_est is not None else int(meta.get("input_tokens_est", 0) or 0)
        ttft_target_ms = int(ttft_target_ms) if ttft_target_ms is not None else int(meta.get("ttft_target_ms", 0) or 0)
        plant_runtime_ms_ref = int(plant_runtime_ms_ref) if plant_runtime_ms_ref is not None else int(meta.get("plant_runtime_ms_ref", 0) or 0)

        feat: List[float] = [
            math.log1p(max(0, len(prompt))),
            math.log1p(max(0, input_tokens_est)),
            math.log1p(max(0, max_new_tokens)),
            math.log1p(max(0, slo_ms)),
            math.log1p(max(0, ttft_target_ms)),
            math.log1p(max(0, plant_runtime_ms_ref)),
            1.0 if bool(meta.get("alarm", False)) else 0.0,
            1.0 if api in {"realtime", "control"} else 0.0,
            1.0 if api in {"batch", "offline"} else 0.0,
            1.0 if urgent_cnt > 0 else 0.0,
            float(urgent_cnt),
            1.0 if vision_cnt > 0 else 0.0,
            float(vision_cnt),
            1.0 if background_cnt > 0 else 0.0,
            float(background_cnt),
            1.0 if action_cnt > 0 else 0.0,
            float(action_cnt),
            has_history,
            has_structured_output,
        ]
        feat.extend([1.0 if source == x else 0.0 for x in self.SOURCE_ORDER])
        feat.extend([1.0 if api == x else 0.0 for x in self.API_ORDER])
        return feat

    def _normalize(self, feat: Sequence[float]) -> List[float]:
        out: List[float] = []
        for x, mu, sd in zip(feat, self.feature_mean, self.feature_std):
            if abs(sd) <= 1e-12:
                out.append(float(x) - float(mu))
            else:
                out.append((float(x) - float(mu)) / float(sd))
        return out

    def _logits(self, feat: Sequence[float]) -> List[float]:
        x = self._normalize(feat)
        logits: List[float] = []
        for c in range(3):
            s = self.bias[c]
            wc = self.weights[c]
            for j in range(len(x)):
                s += wc[j] * x[j]
            logits.append(float(s))
        return logits

    def predict(
        self,
        prompt: str,
        meta: Dict[str, Any],
        *,
        slo_ms: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        input_tokens_est: Optional[int] = None,
        ttft_target_ms: Optional[int] = None,
        plant_runtime_ms_ref: Optional[int] = None,
    ) -> PriorityDecision:
        if not self.enabled:
            return PriorityDecision(
                priority_level=1,
                score=0.0,
                prob_realtime=0.0,
                criticality_label="background",
                criticality_prior=0.0,
                uncertainty=0.0,
                probs={"background": 1.0, "important": 0.0, "critical": 0.0},
            )

        feat = self.extract_vector(
            prompt,
            meta,
            slo_ms=slo_ms,
            max_new_tokens=max_new_tokens,
            input_tokens_est=input_tokens_est,
            ttft_target_ms=ttft_target_ms,
            plant_runtime_ms_ref=plant_runtime_ms_ref,
        )
        logits = self._logits(feat)
        probs_list = _softmax(logits)
        probs = {c: float(p) for c, p in zip(self.CLASS_ORDER, probs_list)}

        criticality_prior = 0.0
        for c in self.CLASS_ORDER:
            criticality_prior += self.PRIOR_VALUES[c] * probs[c]
        prob_realtime = float(probs["important"] + probs["critical"])
        uncertainty = max(0.0, 1.0 - max(probs_list))
        score = max(0.0, min(1.0, criticality_prior * (1.0 + self.uncertainty_lambda * uncertainty)))

        # 低抖动分层：按 task_family|source|api 做 EMA 与滞回，减少跨任务族的脏提升。
        task_family = str(meta.get("task_family") or meta.get("family") or "global")
        key = task_family + "|" + str(meta.get("source", "global")) + "|" + str(meta.get("api", ""))
        prev = self._ema_by_key.get(key, criticality_prior)
        ema = self.ema_alpha * criticality_prior + (1.0 - self.ema_alpha) * prev
        self._ema_by_key[key] = ema

        critical_post = float(probs["critical"])
        realtime_post = float(probs["important"] + probs["critical"])

        prev_level = self._level_by_key.get(key, 1)
        level = prev_level
        if prev_level <= 2 and critical_post >= self.critical_up:
            level = 3
        elif prev_level == 3 and max(critical_post, ema) >= self.critical_down:
            level = 3
        elif realtime_post >= self.threshold_up or ema >= self.threshold_up:
            level = 2
        elif realtime_post <= self.threshold_down and ema <= self.threshold_down:
            level = 1
        self._level_by_key[key] = level

        criticality_label = self.CLASS_ORDER[max(range(3), key=lambda i: probs_list[i])]
        return PriorityDecision(
            priority_level=int(level),
            score=float(ema),
            prob_realtime=float(prob_realtime),
            criticality_label=str(criticality_label),
            criticality_prior=float(criticality_prior),
            uncertainty=float(uncertainty),
            probs=probs,
        )
