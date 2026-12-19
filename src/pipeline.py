"""三级决策链路：规则校验 → 模型分派 → 置信度路由。"""
from __future__ import annotations

import time

import joblib
import numpy as np

from .config import MODEL_DIR, line_name, risk_name
from .rules_engine import RuleEngine

DECISION_NAMES = {
    "auto_submit": "自动报送",
    "human_review": "人工复核",
    "return_supplement": "退回补录",
    "transfer_channel": "转非金融通道",
}


class ComplaintPipeline:
    """加载双任务模型与规则引擎，输出单条投诉的完整分派结果与决策轨迹。"""

    def __init__(self, model_dir=None, compact: bool = True) -> None:
        model_dir = model_dir or MODEL_DIR
        line_vec_name = "compact_line_vectorizer.joblib" if compact else "line_vectorizer.joblib"
        line_clf_name = "compact_line_clf.joblib" if compact else "line_clf.joblib"
        self.line_vec = joblib.load(model_dir / line_vec_name)
        self.risk_vec = joblib.load(model_dir / "risk_vectorizer.joblib")
        self.line_clf = joblib.load(model_dir / line_clf_name)
        self.risk_clf = joblib.load(model_dir / "risk_clf.joblib")
        self.engine = RuleEngine()
        self.routing = self.engine.routing

    # ---------- 模型推理 ----------
    def model_predict(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        line_proba = self.line_clf.predict_proba(self.line_vec.transform(texts))
        risk_proba = self.risk_clf.predict_proba(self.risk_vec.transform(texts))
        return line_proba, risk_proba

    # ---------- 单条决策 ----------
    def predict(self, text: str, context: dict | None = None) -> dict:
        t0 = time.perf_counter()
        trace: list[dict] = []

        t = time.perf_counter()
        rules = self.engine.evaluate(text, context)
        trace.append({
            "stage": "rules", "title": "前置校验规则",
            "ms": round((time.perf_counter() - t) * 1000, 2),
            "detail": f"命中 {len(rules.matched)} 条规则" if rules.matched else "未命中硬约束",
        })

        if rules.terminated:
            decision = "return_supplement" if rules.reject else "transfer_channel"
            trace.append({
                "stage": "route", "title": "规则终止", "ms": 0.0,
                "detail": "规则阶段直接终止，不进入模型分派"})
            return {
                "text": text,
                "decision": decision,
                "decision_name": DECISION_NAMES[decision],
                "line": None, "risk": None,
                "rules": rules.matched, "flags": rules.flags,
                "reasons": [m["reason"] for m in rules.matched],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "trace": trace,
            }

        t = time.perf_counter()
        line_proba, risk_proba = self.model_predict([text])
        line_p, risk_p = line_proba[0], risk_proba[0]
        line_classes = list(self.line_clf.classes_)
        risk_classes = [int(x) for x in self.risk_clf.classes_]
        line_id = line_classes[int(np.argmax(line_p))]
        risk_level = risk_classes[int(np.argmax(risk_p))]
        line_conf = float(np.max(line_p))
        risk_conf = float(np.max(risk_p))
        trace.append({
            "stage": "model", "title": "双任务模型分派",
            "ms": round((time.perf_counter() - t) * 1000, 2),
            "detail": f"{line_name(line_id)}/{risk_name(risk_level)}，"
                      f"置信度 {line_conf:.2f}/{risk_conf:.2f}",
        })

        reasons: list[str] = []
        if rules.force_risk is not None and int(rules.force_risk) > risk_level:
            risk_level = int(rules.force_risk)
            risk_conf = 1.0
            reasons.append(f"规则覆盖风险等级为{risk_name(risk_level)}")
        if rules.force_line:
            line_id = rules.force_line
            line_conf = 1.0
            reasons.append(f"规则指定条线为{line_name(line_id)}")

        always_human = set(self.routing.get("always_human_risk_levels", []))
        needs_human = False
        if rules.route_human:
            needs_human = True
            reasons.append("规则要求人工复核")
        if risk_level in always_human:
            needs_human = True
            reasons.append(f"{risk_name(risk_level)}风险按合规要求强制人工复核")
        if line_conf < float(self.routing.get("line_confidence", 0.55)):
            needs_human = True
            reasons.append(f"条线置信度 {line_conf:.2f} 低于阈值")
        if risk_conf < float(self.routing.get("risk_confidence", 0.50)) and risk_level not in always_human:
            needs_human = True
            reasons.append(f"风险置信度 {risk_conf:.2f} 低于阈值")

        decision = "human_review" if needs_human else "auto_submit"
        trace.append({
            "stage": "route", "title": "置信度路由", "ms": 0.0,
            "detail": DECISION_NAMES[decision] + (("：" + "；".join(reasons)) if reasons else ""),
        })

        return {
            "text": text,
            "decision": decision,
            "decision_name": DECISION_NAMES[decision],
            "line": {
                "id": line_id, "name": line_name(line_id), "confidence": round(line_conf, 4),
                "probs": sorted(
                    [{"id": c, "name": line_name(c), "p": round(float(p), 4)}
                     for c, p in zip(line_classes, line_p)],
                    key=lambda x: -x["p"]),
            },
            "risk": {
                "level": risk_level, "name": risk_name(risk_level),
                "confidence": round(risk_conf, 4),
                "overridden": bool(rules.force_risk is not None and int(rules.force_risk) >= risk_level),
                "probs": sorted(
                    [{"level": c, "name": risk_name(c), "p": round(float(p), 4)}
                     for c, p in zip(risk_classes, risk_p)],
                    key=lambda x: -x["p"]),
            },
            "rules": rules.matched, "flags": rules.flags,
            "reasons": reasons,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "trace": trace,
        }

    def predict_batch(self, texts: list[str], contexts: list[dict] | None = None) -> list[dict]:
        return [self.predict(t, (contexts or [{}] * len(texts))[i]) for i, t in enumerate(texts)]
