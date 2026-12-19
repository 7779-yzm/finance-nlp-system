"""阈值标定：在隔离验证集上搜索置信度阈值。

目标：在“自动报送差错率 ≤ 目标值”的前提下，最大化自动报送比例
（等价于把人工复核量压到最低），输出标定曲线与最终阈值。

用法：
    python -m src.calibrate            # 仅输出报告
    python -m src.calibrate --write    # 将阈值写回 config/rules.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .config import CONFIG_DIR, PROCESSED_DIR, REPORT_DIR, rules_spec, write_json
from .pipeline import ComplaintPipeline
from .rules_engine import RuleEngine


def load_split(name: str) -> list[dict]:
    with open(PROCESSED_DIR / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="置信度阈值标定")
    parser.add_argument("--target-error", type=float, default=0.013)
    parser.add_argument("--max-review", type=float, default=0.40)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    rows = load_split("val")
    texts = [r["text"] for r in rows]
    gold_lines = [r["line_id"] for r in rows]
    gold_risks = [int(r["risk_level"]) for r in rows]

    pipeline = ComplaintPipeline()
    engine = RuleEngine()
    line_proba, risk_proba = pipeline.model_predict(texts)
    line_classes = list(pipeline.line_clf.classes_)
    risk_classes = [int(x) for x in pipeline.risk_clf.classes_]

    items = []
    for i, text in enumerate(texts):
        rules = engine.evaluate(text)
        line_pred = line_classes[int(np.argmax(line_proba[i]))]
        risk_pred = risk_classes[int(np.argmax(risk_proba[i]))]
        risk_level = max(risk_pred, rules.force_risk or 0)
        items.append({
            "line_pred": line_pred, "risk_pred": risk_pred,
            "line_conf": float(np.max(line_proba[i])),
            "risk_conf": 1.0 if (rules.force_risk or 0) > risk_pred else float(np.max(risk_proba[i])),
            "risk_level": risk_level,
            "rule_human": rules.route_human,
            "terminated": rules.terminated,
            "gold_line": gold_lines[i], "gold_risk": gold_risks[i],
        })

    always_human = set(engine.routing.get("always_human_risk_levels", []))
    curve = []
    feasible_best = None
    fallback_best = None
    global_best = None
    grid = [round(x, 2) for x in np.arange(0.30, 1.0, 0.03)]
    for lc in grid:
        for rc in grid:
            auto = human = errors = 0
            for it in items:
                if it["terminated"]:
                    continue
                need = (it["rule_human"] or it["risk_level"] in always_human
                        or it["line_conf"] < lc or it["risk_conf"] < rc)
                if need:
                    human += 1
                    continue
                auto += 1
                if it["line_pred"] != it["gold_line"] or it["risk_level"] != it["gold_risk"]:
                    errors += 1
            total = len(items)
            err_rate = errors / max(1, auto)
            review_rate = human / max(1, total)
            row = {"line_confidence": lc, "risk_confidence": rc,
                   "auto_rate": round(auto / total, 4),
                   "review_rate": round(review_rate, 4),
                   "auto_error_rate": round(err_rate, 4)}
            curve.append(row)
            if review_rate <= args.max_review:
                if err_rate <= args.target_error:
                    key = (row["auto_rate"], -err_rate)
                    if feasible_best is None or key > feasible_best[0]:
                        feasible_best = (key, row)
                key2 = (-err_rate, row["auto_rate"])
                if fallback_best is None or key2 > fallback_best[0]:
                    fallback_best = (key2, row)
            key3 = (-err_rate, row["auto_rate"])
            if global_best is None or key3 > global_best[0]:
                global_best = (key3, row)

    selected = (feasible_best or fallback_best or global_best)[1]
    report = {
        "val_size": len(items),
        "target_error": args.target_error,
        "max_review": args.max_review,
        "selected": selected,
        "curve": sorted(curve, key=lambda r: -r["auto_rate"])[:40],
    }
    write_json(REPORT_DIR / "calibration.json", report)
    print(json.dumps(selected, ensure_ascii=False, indent=2))

    if args.write:
        spec = rules_spec()
        spec.setdefault("routing", {})["line_confidence"] = selected["line_confidence"]
        spec["routing"]["risk_confidence"] = selected["risk_confidence"]
        path = CONFIG_DIR / "rules.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(spec, f, ensure_ascii=False, indent=2)
        print(f"[calibrate] 阈值已写回 {path}")


if __name__ == "__main__":
    main()
