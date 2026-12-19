"""公开投诉数据采集：新浪黑猫投诉公开接口。

数据来源：黑猫投诉（https://tousu.sina.com.cn）公开可见的投诉列表与摘要，
仅采集标题、摘要、诉求、问题类型、被诉企业、时间等公开字段，不采集投诉人信息。
采集结果用于本项目的数据工程演示与弱监督标注，不做二次分发。

用法：
    python -m src.crawl_sina --pages 50 --out data/raw/sina_raw.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .config import RAW_DIR, taxonomy

API = "https://tousu.sina.com.cn/api/index/feed"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
FINANCE_HINTS = [
    "银行", "信用卡", "贷款", "借款", "分期", "保险", "理财", "基金", "支付", "钱包",
    "金融", "征信", "利率", "息费", "催收", "还款", "账户", "存款", "证券", "期货",
]


def _finance_terms() -> list[str]:
    terms: list[str] = []
    for line in taxonomy()["lines"]:
        terms.extend(line["keywords"])
    return sorted({t for t in terms + FINANCE_HINTS if len(t) >= 2})


def _fetch(url: str, retries: int = 3) -> dict | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://tousu.sina.com.cn/"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8", "ignore"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(1.2 * (attempt + 1))
    return None


def _clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = text.replace("&nbsp;", " ").replace("\u3000", " ")
    return re.sub(r"\s+", " ", text).strip()


def crawl(pages: int, sleep: float) -> tuple[list[dict], dict]:
    terms = _finance_terms()
    rows: list[dict] = []
    seen: set[str] = set()
    stats = {"pages_requested": pages, "pages_ok": 0, "raw_items": 0, "finance_items": 0, "duplicates": 0}

    for page in range(1, pages + 1):
        payload = _fetch(f"{API}?type=1&page_size=10&page={page}")
        if not payload:
            stats["stopped_at_page"] = page
            break
        status = payload.get("result", {}).get("status", {})
        lists = payload.get("result", {}).get("data", {}).get("lists", [])
        if status.get("code") != 0 or not lists:
            # 公开接口在深翻页时要求登录，属于正常边界，不视为失败
            stats["stopped_at_page"] = page
            stats["stop_reason"] = status.get("msg", "empty")
            break
        stats["pages_ok"] += 1
        for item in lists:
            main = item.get("main", {})
            stats["raw_items"] += 1
            title = _clean_text(main.get("title", ""))
            summary = _clean_text(main.get("summary", ""))
            text = f"{title}。{summary}" if summary else title
            hit = [t for t in terms if t in text]
            if not hit:
                continue
            cid = str(main.get("id") or "")
            if not cid or cid in seen:
                stats["duplicates"] += 1
                continue
            seen.add(cid)
            ts = main.get("timestamp")
            try:
                dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone().isoformat()
            except (TypeError, ValueError):
                dt = ""
            rows.append(
                {
                    "id": f"HM{cid}",
                    "source": "sina_heimao",
                    "source_url": f"https://tousu.sina.com.cn/complaint/view/{cid}/",
                    "title": title,
                    "summary": summary,
                    "text": text,
                    "appeal": _clean_text(main.get("appeal", "")),
                    "issue": _clean_text(main.get("issue", "")),
                    "company": _clean_text(main.get("cotitle", "")),
                    "published_at": dt,
                    "crawl_time": datetime.now().isoformat(timespec="seconds"),
                    "keyword_hits": hit[:8],
                }
            )
        time.sleep(sleep + random.random() * 0.25)

    stats["finance_items"] = len(rows)
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="采集黑猫投诉公开金融类投诉")
    parser.add_argument("--pages", type=int, default=45, help="翻页数（公开接口约 40-50 页后需登录）")
    parser.add_argument("--sleep", type=float, default=0.4, help="每页间隔秒数")
    parser.add_argument("--out", type=str, default=str(RAW_DIR / "sina_raw.jsonl"))
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, stats = crawl(args.pages, args.sleep)
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out.parent / "crawl_meta.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[crawl] 采集完成：金融类 {len(rows)} 条 → {out}")
    print(f"[crawl] 统计：{json.dumps(stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
