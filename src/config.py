"""工程公共配置与路径。

所有脚本均以项目根目录为基准解析路径，保证在任意工作目录下执行结果一致。
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
DEMO_DIR = ROOT / "demo"

for _d in (CONFIG_DIR, RAW_DIR, INTERIM_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR, DEMO_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def load_json(path: Path | str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def taxonomy() -> dict:
    return load_json(CONFIG_DIR / "taxonomy.json")


@lru_cache(maxsize=1)
def rules_spec() -> dict:
    return load_json(CONFIG_DIR / "rules.json")


@lru_cache(maxsize=1)
def pipeline_cfg() -> dict:
    """数据与训练规模参数，可通过环境变量覆盖，便于小样本调试。"""
    default = {
        "n_train": 120000,
        "n_val": 6000,
        "n_test": 6000,
        "major_ratio_train": 0.143,
        "major_ratio_eval": 0.016,
        "train_noise_rate": 0.05,
        "random_seed": 20230930,
    }
    path = CONFIG_DIR / "pipeline.json"
    if path.exists():
        default.update(load_json(path))
    for k in list(default):
        env = os.getenv("NLPF_" + k.upper())
        if env:
            default[k] = type(default[k])(env)
    return default


def line_ids() -> list[str]:
    return [x["id"] for x in taxonomy()["lines"]]


def line_name(line_id: str) -> str:
    for x in taxonomy()["lines"]:
        if x["id"] == line_id:
            return x["name"]
    return line_id


def risk_name(level: int) -> str:
    for x in taxonomy()["risk_levels"]:
        if x["id"] == int(level):
            return x["name"]
    return str(level)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
