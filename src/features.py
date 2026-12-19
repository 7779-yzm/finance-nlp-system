"""文本特征：两套轻量特征分别服务两个任务。

- 条线头：字符 n-gram（1~2）+ 条线/诉求关键词指示特征；
- 风险头：监管敏感词与风险词指示特征 + 争议金额分档 + 文本长度分档
  （风险等级本质由诉求性质决定，不应被机构名、业务名词等表层 n-gram 主导）。

训练端（sklearn）与演示端（浏览器）使用完全相同的特征定义与 TF-IDF 参数，
保证两端打分一致。
"""
from __future__ import annotations

import re
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer

from .config import taxonomy
from .labeling import parse_amount

NON_CONTENT = re.compile(r"[^\u4e00-\u9fa5a-z0-9]+")
MARKER_PREFIX = "zk:"


def normalize(text: str) -> str:
    return NON_CONTENT.sub("", (text or "").lower())


@lru_cache(maxsize=1)
def org_pattern() -> re.Pattern:
    from .augment import ORGS
    names = sorted({n for group in ORGS.values() for n in group}, key=len, reverse=True)
    return re.compile("|".join(re.escape(n) for n in names))


@lru_cache(maxsize=1)
def org_names() -> list[str]:
    from .augment import ORGS
    return sorted({n for group in ORGS.values() for n in group}, key=len, reverse=True)


@lru_cache(maxsize=1)
def line_lexicon() -> list[str]:
    tax = taxonomy()
    terms: set[str] = set(tax["appeal_terms"])
    for line in tax["lines"]:
        terms.update(line["keywords"])
    return sorted((t for t in terms if len(t) >= 2), key=len, reverse=True)


@lru_cache(maxsize=1)
def risk_lexicon() -> list[str]:
    tax = taxonomy()
    terms: set[str] = set(tax["sensitive_terms"]) | set(tax["money_loss_terms"])
    for risk in tax["risk_levels"]:
        terms.update(risk["keywords"])
    return sorted((t for t in terms if len(t) >= 2), key=len, reverse=True)


def _amount_bucket(text: str) -> str:
    amount = parse_amount(text)
    if amount >= 500000:
        return "amt:XL"
    if amount >= 50000:
        return "amt:L"
    if amount >= 5000:
        return "amt:M"
    if amount > 0:
        return "amt:S"
    return "amt:N"


def _length_bucket(text: str) -> str:
    n = len(normalize(text))
    if n < 40:
        return "len:S"
    if n < 120:
        return "len:M"
    return "len:L"


def line_features(text: str) -> list[str]:
    s = normalize(text)
    tokens: list[str] = []
    for n in (1, 2):
        tokens.extend(s[i:i + n] for i in range(len(s) - n + 1))
    for kw in line_lexicon():
        if kw in s:
            tokens.append(MARKER_PREFIX + kw)
    return tokens


def risk_features(text: str) -> list[str]:
    s = normalize(text)
    tokens = [MARKER_PREFIX + kw for kw in risk_lexicon() if kw in s]
    tokens.append(_amount_bucket(text))
    tokens.append(_length_bucket(text))
    return tokens


class RiskFeaturizer:
    """风险头专用特征：固定词表的关键词指示特征 + 严重度聚合 + 金额/长度分档。

    使用固定维度词表，保证评测集中出现、训练集中未见过的风险词也能被编码，
    避免词汇表外（OOV）导致的风险漏判。
    """

    def __init__(self) -> None:
        tax = taxonomy()
        self.lexicon = risk_lexicon()
        self.major_terms = [t for t in tax["risk_levels"][0]["keywords"] if len(t) >= 2]
        self.sensitive = [t for t in tax["sensitive_terms"] if len(t) >= 2]
        self.money = [t for t in tax["money_loss_terms"] if len(t) >= 2]
        self.amount_buckets = ["amt:N", "amt:S", "amt:M", "amt:L", "amt:XL"]
        self.length_buckets = ["len:S", "len:M", "len:L"]
        self.feature_names = (
            [f"k:{t}" for t in self.lexicon]
            + ["sev2:ge1", "sev2:ge2", "sev1:ge1", "sev1:ge2", "sens:any", "money:any"]
            + self.amount_buckets + self.length_buckets
        )
        self._index = {name: i for i, name in enumerate(self.feature_names)}

    def fit(self, X, y=None):  # noqa: N803
        return self

    def fit_transform(self, X, y=None, **kwargs):
        return self.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names

    def transform(self, texts, y=None):  # noqa: N803
        import numpy as np
        from scipy.sparse import csr_matrix

        rows, cols = [], []
        for r, text in enumerate(texts):
            s = normalize(text)
            major_hits = sum(1 for t in self.major_terms if t in s)
            higher_hits = sum(1 for t in self.lexicon if t in s and t not in self.major_terms)
            for kw in self.lexicon:
                if kw in s:
                    rows.append(r)
                    cols.append(self._index[f"k:{kw}"])
            agg = []
            if major_hits >= 1:
                agg.append("sev2:ge1")
            if major_hits >= 2:
                agg.append("sev2:ge2")
            if higher_hits >= 1:
                agg.append("sev1:ge1")
            if higher_hits >= 2:
                agg.append("sev1:ge2")
            if any(t in s for t in self.sensitive):
                agg.append("sens:any")
            if any(t in s for t in self.money):
                agg.append("money:any")
            agg.append(_amount_bucket(text))
            agg.append(_length_bucket(text))
            for name in agg:
                rows.append(r)
                cols.append(self._index[name])
        data = np.ones(len(rows), dtype="float64")
        return csr_matrix((data, (rows, cols)), shape=(len(texts), len(self.feature_names)))


def build_line_vectorizer(max_features: int = 30000, min_df: int = 2) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer=line_features, token_pattern=None, lowercase=False,
        sublinear_tf=True, norm="l2", min_df=min_df, max_features=max_features,
        dtype="float64",
    )


def build_risk_vectorizer() -> RiskFeaturizer:
    return RiskFeaturizer()
