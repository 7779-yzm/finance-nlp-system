"""弱监督标注：业务条线（9 类）与监管风险等级（3 档）。

标注口径与 config/taxonomy.json 一致：
- 条线：诉求词命中数 + 平台问题标签（issue）加权，取最高分；
- 风险：监管敏感词/资金安全词 → 重大；违规收费、拒绝协商等 → 较高；其余 → 一般；
  争议金额 ≥ 50 万时风险等级不小于“较高”。
真实生产环境该字段来自人工标注（Kappa 0.87），此处的弱监督用于可复现的数据构建与回归。
"""
from __future__ import annotations

import re
from functools import lru_cache

from .config import taxonomy

_AMOUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(万元|万|元|块)")


def parse_amount(text: str) -> float:
    """抽取文本中的最大金额（元）。"""
    best = 0.0
    for num, unit in _AMOUNT_RE.findall(text):
        try:
            val = float(num)
        except ValueError:
            continue
        if unit in ("万元", "万"):
            val *= 10000
        best = max(best, val)
    return best


@lru_cache(maxsize=1)
def _lexicon() -> dict:
    tax = taxonomy()
    return {
        "lines": tax["lines"],
        "risks": tax["risk_levels"],
        "sensitive": tax["sensitive_terms"],
        "money_loss": tax["money_loss_terms"],
        "non_finance": tax["non_finance_terms"],
        "finance_terms": sorted({k for line in tax["lines"] for k in line["keywords"]}),
    }


STRONG_FINANCE = ["信用卡", "银行", "贷款", "借款", "保险", "保单", "理赔", "退保", "理财", "基金",
                  "支付", "催收", "息费", "征信", "还款", "账单", "保费", "净值", "赎回", "存款",
                  "消费金融", "小额贷款", "利率", "违约金", "分期", "钱包", "扣款"]
ORG_PAT = re.compile(r"银行|信用卡|消费金融|保险|基金|证券|信托|支付|小额贷款|金融|理财|资产|钱包")


def finance_relevance(text: str, company: str = "") -> int:
    """金融相关性打分：强金融词*2 + 普通金融词*1 + 机构名加分，并扣除非金融域信号。"""
    lex = _lexicon()
    score = 2 * sum(1 for k in STRONG_FINANCE if k in text)
    score += sum(1 for k in lex["finance_terms"] if k in text)
    org_hit = bool(company and ORG_PAT.search(company))
    if org_hit:
        score += 3
    non_finance = sum(1 for k in lex["non_finance"] if k in text)
    if non_finance and not org_hit:
        score -= 2 * non_finance
    return score


def label_line(text: str, issue: str = "") -> tuple[str, list[str]]:
    """返回 (条线 id, 证据词)。"""
    lex = _lexicon()
    best_id, best_score, best_hits = "other", 0.0, []
    for line in lex["lines"]:
        hits = [k for k in line["keywords"] if k in text]
        score = float(len(hits))
        for alias in line.get("issue_aliases", []):
            if alias and alias in issue:
                score += 2.5
        if score > best_score:
            best_id, best_score, best_hits = line["id"], score, hits
    return best_id, best_hits[:6]


def label_risk(text: str, issue: str = "") -> tuple[int, list[str], float]:
    """返回 (风险等级 0/1/2, 证据词, 争议金额)。"""
    lex = _lexicon()
    hits2 = [k for k in lex["risks"][0]["keywords"] if k in text]
    hits1 = [k for k in lex["risks"][1]["keywords"] if k in text]
    sensitive = [k for k in lex["sensitive"] if k in text]
    money = [k for k in lex["money_loss"] if k in text]
    amount = parse_amount(text)

    if hits2 or sensitive:
        level = 2
        evidence = (hits2 + sensitive)[:6]
    elif hits1:
        level = 1
        evidence = hits1[:6]
    else:
        level = 0
        evidence = []
    if amount >= 500000 and level < 1:
        level = 1
        evidence = evidence + ["大额争议"]
    if amount >= 500000 and level == 1 and "监管" in text:
        level = 2
    return level, evidence, amount


def label_record(rec: dict) -> dict:
    text = rec["text"]
    issue = rec.get("issue", "")
    line_id, line_hits = label_line(text, issue)
    risk, risk_hits, amount = label_risk(text, issue)
    rec.update(
        {
            "line_id": line_id,
            "line_evidence": line_hits,
            "risk_level": risk,
            "risk_evidence": risk_hits,
            "amount": amount,
            "label_source": "weak_supervision",
        }
    )
    return rec
