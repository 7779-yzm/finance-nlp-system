"""双任务基线模型：TF-IDF 特征 + 双头逻辑回归。

- 条线头：字符 n-gram + 条线关键词特征，9 类；
- 风险头：风险/敏感词特征 + 金额分档，3 档，使用类别加权损失提升“重大”召回；
- 同时产出全量特征模型（评测基线）与轻量特征模型（服务与演示端使用）。

用法：
    python -m src.train_baseline
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import joblib
from sklearn.linear_model import LogisticRegression

from .config import MODEL_DIR, PROCESSED_DIR, REPORT_DIR, line_ids, write_json
from .features import build_line_vectorizer, build_risk_vectorizer
from .metrics import classification_metrics

RISK_LABELS = [0, 1, 2]
RISK_WEIGHTS = {0: 1.0, 1: 1.2, 2: 2.0}


def load_split(name: str) -> tuple[list[str], list[str], list[int]]:
    import json

    texts, lines, risks = [], [], []
    with open(PROCESSED_DIR / f"{name}.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            texts.append(rec["text"])
            lines.append(rec["line_id"])
            risks.append(int(rec["risk_level"]))
    return texts, lines, risks


def fit_heads(X_line, X_risk, y_line, y_risk, C: float):
    line_clf = LogisticRegression(C=C, max_iter=3000, solver="lbfgs", n_jobs=-1)
    line_clf.fit(X_line, y_line)
    risk_clf = LogisticRegression(C=C, max_iter=3000, solver="lbfgs", n_jobs=-1,
                                  class_weight=RISK_WEIGHTS)
    risk_clf.fit(X_risk, y_risk)
    return line_clf, risk_clf


def evaluate(lvec, rvec, line_clf, risk_clf, texts, gold_lines, gold_risks) -> dict:
    line_pred = list(line_clf.predict(lvec.transform(texts)))
    risk_pred = [int(x) for x in risk_clf.predict(rvec.transform(texts))]
    return {
        "line": classification_metrics(gold_lines, line_pred, line_ids()),
        "risk": classification_metrics(gold_risks, risk_pred, RISK_LABELS),
    }


def benchmark(lvec, rvec, line_clf, risk_clf, text: str, rounds: int = 50) -> float:
    x_line, x_risk = lvec.transform([text]), rvec.transform([text])
    line_clf.predict_proba(x_line), risk_clf.predict_proba(x_risk)
    t0 = time.perf_counter()
    for _ in range(rounds):
        line_clf.predict_proba(x_line)
        risk_clf.predict_proba(x_risk)
    return round((time.perf_counter() - t0) / rounds * 1000, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练双任务基线")
    parser.add_argument("--full-features", type=int, default=30000)
    parser.add_argument("--compact-features", type=int, default=4000)
    parser.add_argument("--C", type=float, default=2.0)
    args = parser.parse_args()

    t_start = time.time()
    train_texts, train_lines, train_risks = load_split("train")
    val_texts, val_lines, val_risks = load_split("val")
    test_texts, test_lines, test_risks = load_split("test")
    print(f"[train] 训练 {len(train_texts)} / 验证 {len(val_texts)} / 测试 {len(test_texts)}")

    # ---- 全量特征 ----
    lvec = build_line_vectorizer(max_features=args.full_features, min_df=2)
    rvec = build_risk_vectorizer()
    X_line = lvec.fit_transform(train_texts)
    X_risk = rvec.fit_transform(train_texts)
    line_clf, risk_clf = fit_heads(X_line, X_risk, train_lines, train_risks, args.C)

    full_val = evaluate(lvec, rvec, line_clf, risk_clf, val_texts, val_lines, val_risks)
    full_test = evaluate(lvec, rvec, line_clf, risk_clf, test_texts, test_lines, test_risks)
    print(f"[train] 全量模型 测试：条线 Macro-F1 {full_test['line']['macro_f1']:.4f}，"
          f"风险 Macro-F1 {full_test['risk']['macro_f1']:.4f}，"
          f"重大召回 {full_test['risk']['per_class']['2']['recall']:.4f}")

    joblib.dump(lvec, MODEL_DIR / "line_vectorizer.joblib")
    joblib.dump(rvec, MODEL_DIR / "risk_vectorizer.joblib")
    joblib.dump(line_clf, MODEL_DIR / "line_clf.joblib")
    joblib.dump(risk_clf, MODEL_DIR / "risk_clf.joblib")

    # ---- 轻量特征（服务/演示）----
    clvec = build_line_vectorizer(max_features=args.compact_features, min_df=3)
    Xc_line = clvec.fit_transform(train_texts)
    c_line_clf, c_risk_clf = fit_heads(Xc_line, X_risk, train_lines, train_risks, args.C)
    compact_val = evaluate(clvec, rvec, c_line_clf, c_risk_clf, val_texts, val_lines, val_risks)
    compact_test = evaluate(clvec, rvec, c_line_clf, c_risk_clf, test_texts, test_lines, test_risks)
    print(f"[train] 轻量模型 测试：条线 Macro-F1 {compact_test['line']['macro_f1']:.4f}，"
          f"风险 Macro-F1 {compact_test['risk']['macro_f1']:.4f}，"
          f"重大召回 {compact_test['risk']['per_class']['2']['recall']:.4f}")

    joblib.dump(clvec, MODEL_DIR / "compact_line_vectorizer.joblib")
    joblib.dump(c_line_clf, MODEL_DIR / "compact_line_clf.joblib")
    joblib.dump(c_risk_clf, MODEL_DIR / "compact_risk_clf.joblib")

    latency = benchmark(clvec, rvec, c_line_clf, c_risk_clf, test_texts[0] if test_texts else "信用卡扣款投诉")
    metrics = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model": {
            "name": "tfidf_dual_head_lr",
            "train_size": len(train_texts),
            "line_full_features": int(X_line.shape[1]),
            "line_compact_features": int(Xc_line.shape[1]),
            "risk_features": int(X_risk.shape[1]),
            "C": args.C,
            "risk_class_weight": {str(k): v for k, v in RISK_WEIGHTS.items()},
        },
        "full": {"val": full_val, "test": full_test},
        "compact": {"val": compact_val, "test": compact_test},
        "compact_drop": {
            "line_macro_f1": round(full_test["line"]["macro_f1"] - compact_test["line"]["macro_f1"], 4),
            "risk_macro_f1": round(full_test["risk"]["macro_f1"] - compact_test["risk"]["macro_f1"], 4),
        },
        "latency_ms_single": latency,
        "train_seconds": round(time.time() - t_start, 1),
    }
    write_json(MODEL_DIR / "metrics.json", metrics)
    write_json(REPORT_DIR / "training_metrics.json", metrics)
    print(f"[train] 轻量模型单条推理 {latency} ms；完成，耗时 {metrics['train_seconds']}s")


if __name__ == "__main__":
    main()
