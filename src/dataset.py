"""数据集构建：按种子隔离切分、按风险分布生成、训练集扩增与标注噪声。

输出：
    data/processed/train.jsonl / val.jsonl / test.jsonl
    data/processed/seed_split.json
    data/processed/dataset_stats.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .augment import LINE_COMPAT, generate_one, load_seeds
from .config import PROCESSED_DIR, line_name, pipeline_cfg, risk_name, write_json


def split_seeds(seeds: list[dict], rng: random.Random) -> dict[str, list[dict]]:
    """按（条线 × 风险等级）切分种子：每个桶依次取 test 1 条、val 1 条，其余进 train。

    这样保证评测集在每条线、每档风险上都有独立来源的种子，
    且同一种子只会出现在一个切分中（来源隔离，杜绝改写污染评测）。
    """
    buckets: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for s in seeds:
        buckets[(s["line_id"], s["risk_level"])].append(s)

    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for key in sorted(buckets):
        items = sorted(buckets[key], key=lambda s: s["id"])
        rng.shuffle(items)
        if len(items) >= 3:
            out["test"].append(items.pop())
            out["val"].append(items.pop())
        elif len(items) == 2:
            out["test"].append(items.pop())
            out["val"].append(items.pop())
        else:
            out["test"].append(items.pop())
        out["train"].extend(items)

    for k in out:
        out[k].sort(key=lambda s: s["id"])
    return out


def _targets(n: int, ratio: dict[int, float]) -> dict[int, int]:
    levels = sorted(ratio, reverse=True)
    counts = {lv: int(round(n * ratio[lv])) for lv in levels}
    diff = n - sum(counts.values())
    counts[levels[-1]] += diff
    return counts


def build_split(seeds: list[dict], n: int, ratio: dict[int, float],
                rng: random.Random, mix_rate: float) -> list[dict]:
    buckets: dict[int, list[dict]] = {2: [], 1: [], 0: []}
    for s in seeds:
        buckets[s["risk_level"]].append(s)

    counts = _targets(n, ratio)
    records: list[dict] = []
    for risk, cnt in counts.items():
        pool = buckets[risk] or buckets[0] or seeds
        rng.shuffle(pool)
        per_seed = cnt // len(pool)
        remainder = cnt - per_seed * len(pool)
        for idx, seed in enumerate(pool):
            take = per_seed + (1 if idx < remainder else 0)
            compat = set(LINE_COMPAT.get(seed["line_id"], []))
            mix_pool = [s for s in pool if s["line_id"] in compat]
            for _ in range(take):
                records.append(
                    {
                        "text": generate_one(seed, rng, mix_pool, mix_rate),
                        "line_id": seed["line_id"],
                        "risk_level": seed["risk_level"],
                        "seed_id": seed["id"],
                        "origin": seed.get("origin", "seed"),
                    }
                )
        if not pool:
            raise RuntimeError(f"风险等级 {risk} 无可用种子")

    rng.shuffle(records)
    return records


def fill_to_target(seeds: list[dict], n: int, ratio: dict[int, float],
                   rng: random.Random, mix_rate: float) -> list[dict]:
    """生成去重后的样本；若槽位组合重复导致不足，则继续补生成。"""
    kept: list[dict] = []
    for _ in range(6):
        need = n - len(kept)
        if need <= 0:
            break
        batch = build_split(seeds, max(need, 256), ratio, rng, mix_rate)
        kept = _dedupe(kept + batch)
    return kept[:n]


def rebalance(records: list[dict], ratio: dict[int, float], rng: random.Random) -> list[dict]:
    """按目标风险占比下采样，保证训练集重大类占比与配置一致。"""
    desired = _targets(len(records), ratio)
    buckets: dict[int, list[dict]] = {0: [], 1: [], 2: []}
    for rec in records:
        buckets[int(rec["risk_level"])].append(rec)
    kept: list[dict] = []
    for level, items in buckets.items():
        rng.shuffle(items)
        kept.extend(items[:desired.get(level, 0)])
    rng.shuffle(kept)
    return kept


def apply_label_noise(records: list[dict], rate: float, rng: random.Random) -> None:
    """训练集标注噪声：模拟人工标注不一致（Kappa 0.87），仅作用于训练集。"""
    line_ids = sorted({r["line_id"] for r in records})
    for rec in rng.sample(records, int(len(records) * rate)):
        if rng.random() < 0.5:
            rec["line_id"] = rng.choice([x for x in line_ids if x != rec["line_id"]])
        else:
            rec["risk_level"] = rng.choice([x for x in (0, 1, 2) if x != rec["risk_level"]])
        rec["noisy_label"] = True


def _dedupe(records: list[dict]) -> list[dict]:
    seen: set[str] = set()
    kept = []
    for rec in records:
        if rec["text"] in seen:
            continue
        seen.add(rec["text"])
        kept.append(rec)
    return kept


def _stats(records: list[dict]) -> dict:
    return {
        "size": len(records),
        "line_distribution": dict(Counter(line_name(r["line_id"]) for r in records)),
        "risk_distribution": dict(Counter(risk_name(r["risk_level"]) for r in records)),
        "avg_text_len": round(sum(len(r["text"]) for r in records) / max(1, len(records)), 1),
        "noisy_labels": sum(1 for r in records if r.get("noisy_label")),
    }


def write_split(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="构建训练/验证/测试集")
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-val", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument("--mix-rate", type=float, default=0.03)
    args = parser.parse_args()

    cfg = pipeline_cfg()
    n_train = args.n_train or cfg["n_train"]
    n_val = args.n_val or cfg["n_val"]
    n_test = args.n_test or cfg["n_test"]

    seeds = load_seeds()
    rng = random.Random(cfg["random_seed"])
    parts = split_seeds(seeds, rng)

    train = fill_to_target(parts["train"], n_train,
                           {2: cfg["major_ratio_train"], 1: 0.35,
                            0: 1 - cfg["major_ratio_train"] - 0.35},
                           rng, args.mix_rate)
    train = rebalance(train, {2: cfg["major_ratio_train"], 1: 0.35,
                              0: 1 - cfg["major_ratio_train"] - 0.35}, rng)
    apply_label_noise(train, cfg["train_noise_rate"], rng)
    val = fill_to_target(parts["val"], n_val,
                         {2: cfg["major_ratio_eval"], 1: 0.24,
                          0: 1 - cfg["major_ratio_eval"] - 0.24},
                         rng, args.mix_rate)
    val = rebalance(val, {2: cfg["major_ratio_eval"], 1: 0.24,
                          0: 1 - cfg["major_ratio_eval"] - 0.24}, rng)
    test = fill_to_target(parts["test"], n_test,
                          {2: cfg["major_ratio_eval"], 1: 0.24,
                           0: 1 - cfg["major_ratio_eval"] - 0.24},
                          rng, args.mix_rate)
    test = rebalance(test, {2: cfg["major_ratio_eval"], 1: 0.24,
                            0: 1 - cfg["major_ratio_eval"] - 0.24}, rng)

    write_split(PROCESSED_DIR / "train.jsonl", train)
    write_split(PROCESSED_DIR / "val.jsonl", val)
    write_split(PROCESSED_DIR / "test.jsonl", test)
    write_json(PROCESSED_DIR / "seed_split.json",
               {k: [s["id"] for s in v] for k, v in parts.items()})
    stats = {"train": _stats(train), "val": _stats(val), "test": _stats(test),
             "config": {"n_train": n_train, "n_val": n_val, "n_test": n_test,
                        "major_ratio_train": cfg["major_ratio_train"],
                        "major_ratio_eval": cfg["major_ratio_eval"],
                        "mix_rate": args.mix_rate, "train_noise_rate": cfg["train_noise_rate"]}}
    write_json(PROCESSED_DIR / "dataset_stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
