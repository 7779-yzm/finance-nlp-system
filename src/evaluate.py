"""评测回归：隔离测试集上的模型指标、三级链路分流与报送差错率。

用法：
    python -m src.evaluate --split test
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import numpy as np

from .config import REPORT_DIR, PROCESSED_DIR, line_ids, risk_name, write_json
from .metrics import classification_metrics, routing_summary
from .pipeline import ComplaintPipeline


def load_split(name: str) -> list[dict]:
    with open(PROCESSED_DIR / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="评测回归")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()

    rows = load_split(args.split)
    texts = [r["text"] for r in rows]
    gold_lines = [r["line_id"] for r in rows]
    gold_risks = [int(r["risk_level"]) for r in rows]

    t0 = time.perf_counter()
    pipeline = ComplaintPipeline()
    line_proba, risk_proba = pipeline.model_predict(texts)
    line_classes = list(pipeline.line_clf.classes_)
    risk_classes = [int(x) for x in pipeline.risk_clf.classes_]
    line_pred = [line_classes[i] for i in np.argmax(line_proba, axis=1)]
    risk_pred = [risk_classes[i] for i in np.argmax(risk_proba, axis=1)]

    model_only = {
        "line": classification_metrics(gold_lines, line_pred, line_ids()),
        "risk": classification_metrics(gold_risks, risk_pred, [0, 1, 2]),
    }

    decisions = [pipeline.predict(text) for text in texts]
    routing = routing_summary(decisions, gold_lines, gold_risks)

    auto_idx = [i for i, d in enumerate(decisions) if d["decision"] == "auto_submit"]
    error_samples = [
        {
            "text": texts[i][:120],
            "gold": f"{gold_lines[i]}/{risk_name(gold_risks[i])}",
            "pred": f"{decisions[i]['line']['id']}/{decisions[i]['risk']['name']}",
            "line_conf": decisions[i]["line"]["confidence"],
            "risk_conf": decisions[i]["risk"]["confidence"],
        }
        for i in auto_idx
        if decisions[i]["line"]["id"] != gold_lines[i] or decisions[i]["risk"]["level"] != gold_risks[i]
    ][:20]

    review_rate = routing["human_review_rate"]
    auto_rate = routing["auto_submit_rate"]
    # 人工成本口径：全人工 3 分钟/件；自动分派 0.5 分钟/件（抽检+确认）
    baseline_minutes = len(rows) * 3
    current_minutes = auto_rate * len(rows) * 0.5 + review_rate * len(rows) * 3
    work_reduction = round(1 - current_minutes / max(1, baseline_minutes), 4)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "split": args.split,
        "test_size": len(rows),
        "model_only": model_only,
        "routing": routing,
        "business": {
            "review_reduction": round(1 - review_rate, 4),
            "work_time_reduction": work_reduction,
            "auto_submit_rate": auto_rate,
            "submission_error_rate": routing["auto_submit_error_rate"],
        },
        "error_samples": error_samples,
        "regression_seconds": elapsed,
        "config": {
            "line_confidence": pipeline.routing.get("line_confidence"),
            "risk_confidence": pipeline.routing.get("risk_confidence"),
            "always_human_risk_levels": pipeline.routing.get("always_human_risk_levels"),
        },
    }
    write_json(REPORT_DIR / "evaluation.json", report)
    print(json.dumps({
        "model_only": {
            "line_macro_f1": model_only["line"]["macro_f1"],
            "risk_macro_f1": model_only["risk"]["macro_f1"],
            "major_recall": model_only["risk"]["per_class"]["2"]["recall"],
        },
        "routing": routing,
        "business": report["business"],
        "regression_seconds": elapsed,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
