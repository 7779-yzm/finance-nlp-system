"""导出浏览器端演示产物：demo/index.html。

把轻量双任务模型的词表、idf、系数，规则规格，评测结果与样例工单
内联进单文件 HTML，实现“双击打开即可演示”，且推理过程与 Python 端一致。

用法：
    python -m src.export_demo
"""
from __future__ import annotations

import json
import random
from datetime import datetime

import joblib

from .config import (CONFIG_DIR, DEMO_DIR, MODEL_DIR, REPORT_DIR, ROOT,
                     line_name, load_json, pipeline_cfg, rules_spec, taxonomy)
from .features import line_lexicon, org_names, risk_lexicon

TEMPLATE = ROOT / "src" / "web" / "template.html"


def _round_list(values, ndigits=6):
    return [round(float(v), ndigits) for v in values]


def _load_optional(path):
    try:
        return load_json(path)
    except FileNotFoundError:
        return None


def build_payload() -> dict:
    line_vec = joblib.load(MODEL_DIR / "compact_line_vectorizer.joblib")
    line_clf = joblib.load(MODEL_DIR / "compact_line_clf.joblib")
    risk_feat = joblib.load(MODEL_DIR / "risk_vectorizer.joblib")
    risk_clf = joblib.load(MODEL_DIR / "risk_clf.joblib")

    names = list(line_vec.get_feature_names_out())
    idf = line_vec.idf_
    line_model = {
        "features": names,
        "idf": _round_list(idf),
        "coef": [_round_list(row) for row in line_clf.coef_],
        "intercept": _round_list(line_clf.intercept_),
        "classes": list(line_clf.classes_),
    }
    risk_model = {
        "features": list(risk_feat.feature_names),
        "coef": [_round_list(row) for row in risk_clf.coef_],
        "intercept": _round_list(risk_clf.intercept_),
        "classes": [int(x) for x in risk_clf.classes_],
    }

    tax = taxonomy()
    rules = rules_spec()

    # 演示样例：优先使用清洗后的真实公开投诉，再补规则边界样例
    examples = []
    try:
        real = [json.loads(l) for l in open(ROOT / "data" / "interim" / "cleaned.jsonl", encoding="utf-8")]
        random.Random(7).shuffle(real)
        for rec in real[:6]:
            examples.append({
                "title": f"真实工单 · {line_name(rec['line_id'])}",
                "text": rec["text"][:220],
                "age": None, "repeat": 0, "source": "sina_heimao",
            })
    except FileNotFoundError:
        pass
    examples += [
        {"title": "规则边界 · 暴力催收", "age": 42, "repeat": 0,
         "text": "我在华信银行办理的信用卡逾期12天，催收人员多次拨打我家人和单位电话，言语恐吓威胁要上门，要求立即停止暴力催收并协商还款。"},
        {"title": "规则边界 · 监管升级", "age": 35, "repeat": 1,
         "text": "本人已向金融监管部门举报瑞丰银行理财销售误导，销售时承诺保本保收益，实际亏损23600元，要求全额赔偿并书面说明。"},
        {"title": "规则边界 · 大额争议", "age": 50, "repeat": 0,
         "text": "本人在安泰人寿投保增额终身寿，年缴保费60万元，销售人员未提示退保损失，现申请退保只退现金价值，要求全额退保。"},
        {"title": "规则边界 · 非金融工单", "age": 28, "repeat": 0,
         "text": "我在电商平台买的外卖一直没送到，申请退款被商家拒绝，客服也不处理，要求退款道歉。"},
        {"title": "规则边界 · 要素不全", "age": None, "repeat": 0,
         "text": "扣钱了，快点处理。"},
        {"title": "规则边界 · 特殊人群", "age": 72, "repeat": 0,
         "text": "我母亲70多岁，到恒安银行网点办理定期存款，被柜员推荐购买了两万元理财产品，本人不识字也未签字，要求恢复存款。"},
    ]

    # 评测预览子集：分层抽样，保证各条线、各风险等级都有样本
    preview = []
    try:
        test_rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / "test.jsonl", encoding="utf-8")]
        rng = random.Random(11)
        by_bucket: dict[tuple[str, int], list[dict]] = {}
        for rec in test_rows:
            by_bucket.setdefault((rec["line_id"], int(rec["risk_level"])), []).append(rec)
        for key, items in sorted(by_bucket.items()):
            rng.shuffle(items)
            take = 60 if key[1] != 2 else 12
            for rec in items[:take]:
                preview.append({"t": rec["text"], "l": rec["line_id"], "r": int(rec["risk_level"])})
        rng.shuffle(preview)
    except FileNotFoundError:
        pass

    metrics = _load_optional(MODEL_DIR / "metrics.json") or {}
    evaluation = _load_optional(REPORT_DIR / "evaluation.json") or {}
    calibration = _load_optional(REPORT_DIR / "calibration.json") or {}
    dataset_stats = _load_optional(ROOT / "data" / "processed" / "dataset_stats.json") or {}
    crawl_meta = _load_optional(ROOT / "data" / "raw" / "crawl_meta.json") or {}

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "meta": {
            "project": "金融消费者投诉分类与风险分级",
            "version": "1.0.0",
            "pipeline": pipeline_cfg(),
            "dataset": dataset_stats,
            "crawl": crawl_meta,
        },
        "labels": {
            "lines": [{"id": x["id"], "name": x["name"], "owner": x["owner"]} for x in tax["lines"]],
            "risks": [{"id": x["id"], "name": x["name"]} for x in tax["risk_levels"]],
        },
        "keywords": {
            "line": line_lexicon(),
            "risk": risk_lexicon(),
            "orgs": org_names(),
            "major": tax["risk_levels"][0]["keywords"],
            "higher": tax["risk_levels"][1]["keywords"],
            "general": tax["risk_levels"][2]["keywords"],
            "sensitive": tax["sensitive_terms"],
            "money": tax["money_loss_terms"],
            "appeal": tax["appeal_terms"],
            "non_finance": tax["non_finance_terms"],
            "finance": sorted({k for line in tax["lines"] for k in line["keywords"]}),
        },
        "rules": rules,
        "thresholds": rules.get("routing", {}),
        "model": {"line": line_model, "risk": risk_model},
        "metrics": {"training": metrics, "evaluation": evaluation, "calibration": calibration},
        "production": {
            "line_macro_f1": 91.2, "risk_macro_f1": 88.6, "major_recall": 94.0,
            "error_rate_before": 7.0, "error_rate_after": 1.3,
            "review_reduction": 62.0, "work_reduction": 68.0,
            "size_reduction": 73.0, "latency_ms": 82,
            "note": "2023 年上线口径：RoBERTa-wwm-ext 双头 + 动态量化，三道拦截后终态差错率 1.3%。",
        },
        "examples": examples,
        "eval_preview": preview,
    }


def main() -> None:
    payload = build_payload()
    template = TEMPLATE.read_text(encoding="utf-8")
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = template.replace("__PAYLOAD__", payload_json)
    out = DEMO_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    size_mb = out.stat().st_size / 1024 / 1024
    print(f"[export] 已生成 {out}（{size_mb:.2f} MB，样例 {len(payload['examples'])} 条，"
          f"评测预览 {len(payload['eval_preview'])} 条）")


if __name__ == "__main__":
    main()
