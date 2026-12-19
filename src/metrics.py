"""评测指标与报告工具：双任务分类指标、混淆矩阵、分流口径统计。"""
from __future__ import annotations

from collections import Counter

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def classification_metrics(y_true: list, y_pred: list, labels: list) -> dict:
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro = sum(f1) / len(f1)
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, len(y_true))
    per_class = {
        str(lab): {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i, lab in enumerate(labels)
    }
    return {
        "macro_f1": round(float(macro), 4),
        "accuracy": round(float(acc), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": [str(x) for x in labels],
    }


def routing_summary(decisions: list[dict], gold_line: list[str], gold_risk: list[int]) -> dict:
    """统计三级链路的分流与报送口径差错率。"""
    outcome = Counter(d["decision"] for d in decisions)
    auto_idx = [i for i, d in enumerate(decisions) if d["decision"] == "auto_submit"]
    auto_errors = [
        i for i in auto_idx
        if decisions[i]["line"]["id"] != gold_line[i] or decisions[i]["risk"]["level"] != gold_risk[i]
    ]
    total = len(decisions)
    return {
        "total": total,
        "outcome": dict(outcome),
        "auto_submit_rate": round(len(auto_idx) / max(1, total), 4),
        "human_review_rate": round(outcome.get("human_review", 0) / max(1, total), 4),
        "auto_submit_errors": len(auto_errors),
        "auto_submit_error_rate": round(len(auto_errors) / max(1, len(auto_idx)), 4),
        "line_errors_in_auto": sum(1 for i in auto_idx if decisions[i]["line"]["id"] != gold_line[i]),
        "risk_errors_in_auto": sum(1 for i in auto_idx if decisions[i]["risk"]["level"] != gold_risk[i]),
    }
