"""决策层：声明式规则引擎。

规则规格见 config/rules.json，Python 端与演示端执行同一份规格，
动作类型：
    reject       退回补录（不进入模型）
    transfer     转非金融通道
    route_human  强制人工复核
    force_risk   覆盖风险等级（合规硬约束）
    flag         打标继续流转
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import rules_spec, taxonomy
from .labeling import parse_amount


@dataclass
class RuleResult:
    reject: bool = False
    transfer: bool = False
    route_human: bool = False
    force_risk: int | None = None
    force_line: str | None = None
    flags: list[str] = field(default_factory=list)
    matched: list[dict] = field(default_factory=list)

    @property
    def terminated(self) -> bool:
        return self.reject or self.transfer


class RuleEngine:
    def __init__(self, spec: dict | None = None) -> None:
        self.spec = spec or rules_spec()
        tax = taxonomy()
        finance_terms = sorted({k for line in tax["lines"] for k in line["keywords"]})
        self.terms = {
            "appeal_terms": tax["appeal_terms"],
            "finance_terms": finance_terms,
            "non_finance_terms": tax["non_finance_terms"],
            "sensitive_terms": tax["sensitive_terms"],
            "money_loss_terms": tax["money_loss_terms"],
            "risk2_terms": tax["risk_levels"][0]["keywords"],
            "risk1_terms": tax["risk_levels"][1]["keywords"],
        }
        self.routing = self.spec.get("routing", {})

    # ---------- 条件求值 ----------
    def _values(self, cond: dict) -> list[str]:
        if "value_ref" in cond:
            return self.terms.get(cond["value_ref"], [])
        return cond.get("value", [])

    def _eval(self, cond: dict, ctx: dict) -> bool:
        if "all" in cond:
            return all(self._eval(c, ctx) for c in cond["all"])
        if "any" in cond:
            return any(self._eval(c, ctx) for c in cond["any"])
        op = cond.get("op")
        text = ctx.get("text", "")
        if op == "text_len_lt":
            return len(text.strip()) < cond["value"]
        if op == "contains_any":
            return any(v in text for v in self._values(cond))
        if op == "contains_all":
            return all(v in text for v in self._values(cond))
        if op == "not_contains_any":
            return not any(v in text for v in self._values(cond))
        if op == "regex":
            return re.search(cond["value"], text) is not None
        if op == "amount_gte":
            return parse_amount(text) >= cond["value"]
        if op == "history_repeat_gte":
            return int(ctx.get("history_repeat", 0)) >= cond["value"]
        if op == "age_gte":
            age = ctx.get("customer_age")
            return age is not None and int(age) >= cond["value"]
        if op == "age_lte":
            age = ctx.get("customer_age")
            return age is not None and int(age) <= cond["value"]
        raise ValueError(f"未知规则算子: {op}")

    # ---------- 规则执行 ----------
    def evaluate(self, text: str, context: dict | None = None) -> RuleResult:
        ctx = {"text": text, **(context or {})}
        result = RuleResult()
        for rule in self.spec.get("rules", []):
            if not self._eval(rule["when"], ctx):
                continue
            action = rule["action"]
            result.matched.append({
                "id": rule["id"], "name": rule["name"],
                "action": action, "reason": rule["reason"],
            })
            if action == "reject":
                result.reject = True
            elif action == "transfer":
                result.transfer = True
            elif action == "route_human":
                result.route_human = True
            elif action == "force_risk":
                level = int(rule.get("action_value", 2))
                result.force_risk = max(level, result.force_risk or 0)
            elif action == "force_line":
                result.force_line = rule.get("action_value")
            elif action == "flag":
                value = rule.get("action_value", rule["id"])
                if value not in result.flags:
                    result.flags.append(value)
            if rule.get("also_route_human"):
                result.route_human = True
        return result
