"""数据清洗：脱敏、去重、金融域过滤、弱监督标注。

用法：
    python -m src.clean --in data/raw/sina_raw.jsonl --out data/interim/cleaned.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .config import INTERIM_DIR, line_name, risk_name, write_json
from .labeling import finance_relevance, label_record

PHONE = re.compile(r"1[3-9]\d{9}")
ID_CARD = re.compile(r"\d{17}[\dXx]")
BANK_CARD = re.compile(r"\b\d{16,19}\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
ORDER_NO = re.compile(r"\b\d{12,}\b")
SPACES = re.compile(r"\s+")


def desensitize(text: str, company: str) -> str:
    """去除手机号、身份证、银行卡、邮箱、长订单号，并将被诉机构名替换为占位。"""
    text = PHONE.sub("[手机号]", text)
    text = ID_CARD.sub("[身份证]", text)
    text = BANK_CARD.sub("[卡号]", text)
    text = EMAIL.sub("[邮箱]", text)
    text = ORDER_NO.sub("[单号]", text)
    if company and len(company) >= 2:
        text = text.replace(company, "该机构")
    return SPACES.sub(" ", text).strip()


def shingles(text: str, k: int = 12) -> set[str]:
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", text)
    return {text[i:i + k] for i in range(max(0, len(text) - k + 1))} or {text}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def dedupe(records: list[dict], threshold: float = 0.85) -> tuple[list[dict], int]:
    kept: list[dict] = []
    kept_shingles: list[set[str]] = []
    seen_exact: set[str] = set()
    dropped = 0
    for rec in records:
        norm = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", rec["text"])
        exact = hashlib.md5(norm.encode("utf-8")).hexdigest()
        if exact in seen_exact:
            dropped += 1
            continue
        sh = shingles(norm)
        if any(jaccard(sh, prev) >= threshold for prev in kept_shingles):
            dropped += 1
            continue
        seen_exact.add(exact)
        kept.append(rec)
        kept_shingles.append(sh)
    return kept, dropped


def main() -> None:
    parser = argparse.ArgumentParser(description="清洗黑猫投诉公开数据")
    parser.add_argument("--in", dest="inp", default="data/raw/sina_raw.jsonl")
    parser.add_argument("--out", dest="out", default=str(INTERIM_DIR / "cleaned.jsonl"))
    parser.add_argument("--min-relevance", type=int, default=2)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.inp, encoding="utf-8") if line.strip()]
    stats = {"input": len(rows), "non_finance_dropped": 0, "short_dropped": 0,
             "dedup_dropped": 0, "output": 0}

    candidates: list[dict] = []
    for rec in rows:
        text = desensitize(rec.get("text", ""), rec.get("company", ""))
        if len(text) < 15:
            stats["short_dropped"] += 1
            continue
        if finance_relevance(text, rec.get("company", "")) < args.min_relevance:
            stats["non_finance_dropped"] += 1
            continue
        rec["text"] = text
        rec["title"] = desensitize(rec.get("title", ""), rec.get("company", ""))
        candidates.append(label_record(rec))

    cleaned, dropped = dedupe(candidates)
    stats["dedup_dropped"] = dropped
    stats["output"] = len(cleaned)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for rec in cleaned:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    line_dist = Counter(line_name(r["line_id"]) for r in cleaned)
    risk_dist = Counter(risk_name(r["risk_level"]) for r in cleaned)
    stats["line_distribution"] = dict(line_dist)
    stats["risk_distribution"] = dict(risk_dist)
    stats["avg_text_len"] = round(sum(len(r["text"]) for r in cleaned) / max(1, len(cleaned)), 1)
    write_json(out.parent / "clean_stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
