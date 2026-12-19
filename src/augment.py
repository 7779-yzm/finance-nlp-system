"""相似案例改写扩增。

基于种子投诉（data/seeds/seed_bank.jsonl）做槽位改写、句式拼装与跨案拼接，
生成大规模训练/验证/测试样本。扩增样本只继承种子的条线与风险标签，
不引入新的事实来源；按种子 id 隔离，避免同一案件同时出现在训练与评测。
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .config import ROOT

SEED_PATH = ROOT / "data" / "seeds" / "seed_bank.jsonl"

ORGS = {
    "credit_card": ["华信银行信用卡中心", "瑞丰银行信用卡中心", "安泰银行信用卡中心", "中原银行信用卡中心"],
    "loan": ["华信银行零售信贷部", "瑞丰银行", "恒安银行", "正阳农商行"],
    "consumer_finance": ["易融消费金融", "鼎盛消费金融", "安捷小额贷款", "汇诚消费金融"],
    "payment": ["汇通支付", "银捷支付", "信付网络", "云汇支付"],
    "wealth": ["华信银行财富管理部", "瑞丰银行理财中心", "安泰基金代销", "恒安银行财富中心"],
    "insurance": ["安泰人寿", "华信财险", "瑞丰保险", "鼎诚保险"],
    "deposit": ["华信银行城东支行", "瑞丰银行营业部", "恒安银行城西网点"],
    "credit_report": ["华信银行", "易融消费金融", "汇通支付"],
    "other": ["华信银行", "瑞丰银行", "恒安银行"],
}

PRODUCTS = {
    "credit_card": ["白金信用卡", "联名信用卡", "账单分期", "现金分期", "信用卡商城商品"],
    "loan": ["装修贷", "经营贷", "车抵贷", "消费贷", "信用贷"],
    "consumer_finance": ["现金借款", "循环额度", "会员服务", "先享后付", "增信服务"],
    "payment": ["快捷支付", "收款码", "聚合支付", "代扣服务", "钱包账户"],
    "wealth": ["净值型理财", "混合基金", "信托计划", "结构性存款", "固收+产品"],
    "insurance": ["百万医疗险", "重疾险", "车险", "增额终身寿", "意外险"],
    "deposit": ["三年定期", "大额存单", "结构性存款", "通知存款"],
    "credit_report": ["信用报告", "贷款记录", "查询授权"],
    "other": ["手机银行", "网上银行", "柜面服务"],
}

APPEALS = {
    "credit_card": ["退还年费", "撤销盗刷账单", "恢复额度", "减免手续费", "停止催收"],
    "loan": ["减免违约金", "办理解押", "出具结清证明", "重新核算利率", "退还多扣款项"],
    "consumer_finance": ["退还砍头息", "停止暴力催收", "按法定利率重算", "立即销账", "取消会员扣费"],
    "payment": ["原路退款", "解除账户冻结", "追回资金", "解除代扣授权", "说明扣款原因"],
    "wealth": ["赎回本金", "赔偿损失", "解除自动续期", "披露产品信息", "撤销交易"],
    "insurance": ["按约赔付", "全额退保", "补发年金", "取消附加险", "说明拒赔依据"],
    "deposit": ["恢复存款", "补足利息", "解除账户限制", "退还管理费", "赔付损失"],
    "credit_report": ["更正征信记录", "撤销查询记录", "删除错误信息", "停止信息泄露", "书面说明"],
    "other": ["改善服务", "安排回电", "修复系统", "书面道歉", "明确处理时限"],
}

AMOUNTS = [str(x) for x in [
    86, 128, 196, 238, 286, 320, 386, 468, 480, 580, 628, 728, 760, 860, 960,
    1160, 1260, 1580, 1680, 1880, 1985, 2260, 2360, 2680, 2880, 3260, 3680,
    3880, 4280, 4680, 5280, 5880, 6180, 6780, 7280, 7600, 8280, 8600, 9280,
    9800, 10800, 11500, 12600, 13600, 15600, 18800, 22800, 28600, 33600,
    46800, 72000, 126000, 258000, 360000]]
SMALL_AMOUNTS = ["86", "128", "196", "238", "320", "468", "580", "760", "880", "1160", "1580", "2360"]
DAYS = ["2", "3", "5", "7", "9", "10", "12", "15", "18", "20", "25", "30", "45", "60"]
DATES = ["2023年1月5日", "2023年1月19日", "2023年2月3日", "2023年2月18日", "2023年3月2日",
         "2023年3月9日", "2023年3月27日", "2023年4月11日", "2023年4月22日", "2023年5月6日",
         "2023年5月17日", "2023年5月29日", "2023年6月8日", "2023年6月14日", "2023年6月26日",
         "2023年7月3日", "2023年7月15日", "2023年7月28日", "2023年8月4日", "2023年8月21日",
         "2023年9月1日", "2023年9月12日", "2023年9月20日", "2023年9月27日"]
CITIES = ["北京", "上海", "杭州", "成都", "郑州", "武汉", "南京", "西安", "长沙", "合肥",
          "济南", "广州", "深圳", "苏州", "重庆", "天津"]

OPENERS = [
    "本人于{date}通过{org}App办理业务，",
    "本人是{org}的存量客户，现投诉如下：",
    "就本人遇到的金融消费纠纷，现向平台投诉{org}：",
    "本人{date}在{city}办理业务时遇到以下问题：",
    "本人使用{org}服务已有两年，近期发生的情况如下：",
    "本人{date}在{city}的{org}网点咨询并办理了相关业务，",
    "现就以下情况向{org}提出投诉：",
    "本人名下{org}账户近期出现异常，具体情况如下：",
]

SUFFIXES = [
    "已多次联系客服未果，现要求{org}在5个工作日内书面答复。",
    "请{org}核实情况并尽快处理，否则本人将继续通过正规渠道反映。",
    "希望平台督促{org}尽快处理，维护金融消费者合法权益。",
    "现要求{org}给出明确的处理时限和书面方案。",
    "问题已持续{days}天，请{org}安排专人对接解决。",
    "本人已保存相关凭证，可随时提供，请{org}尽快核查。",
    "请{org}于{days}日内回复处理结果，并说明收费与计息依据。",
    "如仍无处理结果，本人将保留进一步反映的权利，请{org}重视。",
]

# 允许混排的业务条线（跨条线投诉在真实工单中常见，用于还原标注歧义）
LINE_COMPAT = {
    "credit_card": ["consumer_finance", "loan", "payment"],
    "loan": ["consumer_finance", "credit_card", "deposit"],
    "consumer_finance": ["loan", "credit_card", "credit_report"],
    "payment": ["deposit", "other", "consumer_finance"],
    "wealth": ["deposit", "insurance"],
    "insurance": ["wealth", "deposit"],
    "deposit": ["payment", "wealth", "other"],
    "credit_report": ["consumer_finance", "payment", "credit_card"],
    "other": ["payment", "deposit", "insurance"],
}

REPLACEMENTS = [
    ("本人", "我"),
    ("要求", "希望"),
    ("至今", "到现在"),
    ("客服", "客服人员"),
    ("办理", "申请"),
]

_SENT_SPLIT = re.compile(r"(?<=[。！？；])")


def load_seeds(path: Path | str = SEED_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _slots(line_id: str, rng: random.Random) -> dict:
    return {
        "org": rng.choice(ORGS[line_id]),
        "product": rng.choice(PRODUCTS[line_id]),
        "appeal": rng.choice(APPEALS[line_id]),
        "amount": rng.choice(AMOUNTS),
        "amount2": rng.choice(SMALL_AMOUNTS),
        "days": rng.choice(DAYS),
        "date": rng.choice(DATES),
        "city": rng.choice(CITIES),
        "hours": rng.choice(["1", "2", "3"]),
    }


ALL_ORGS = sorted({org for orgs in ORGS.values() for org in orgs}, key=len, reverse=True)


def _fill_consistent(text: str, slots: dict, rng: random.Random) -> str:
    """统一同一工单内的机构名，避免改写后出现多家机构混指。"""
    try:
        text = text.format_map(slots)
    except (KeyError, IndexError):
        pass
    for org in ALL_ORGS:
        if org in slots["org"] or slots["org"] in org:
            continue
        text = text.replace(org, slots["org"])
    if rng.random() < 0.2:
        old, new = rng.choice(REPLACEMENTS)
        text = text.replace(old, new, 1)
    return text


def _sentences(text: str) -> list[str]:
    return [s for s in _SENT_SPLIT.split(text) if len(s.strip()) >= 6]


def generate_one(seed: dict, rng: random.Random, mix_pool: list[dict], mix_rate: float) -> str:
    line_id = seed["line_id"]
    slots = _slots(line_id, rng)
    parts = [_fill_consistent(seed["text"], slots, rng)]
    if rng.random() < 0.62:
        parts.insert(0, _fill_consistent(rng.choice(OPENERS), slots, rng))
    if rng.random() < 0.58:
        parts.append(_fill_consistent(rng.choice(SUFFIXES), slots, rng))
    if mix_pool and rng.random() < mix_rate:
        other = rng.choice(mix_pool)
        other_slots = dict(slots)
        other_slots["product"] = rng.choice(PRODUCTS[other["line_id"]])
        sents = _sentences(_fill_consistent(other["text"], other_slots, rng))
        if sents:
            parts.insert(rng.randint(1, len(parts)), rng.choice(sents))
    text = "".join(parts)
    return re.sub(r"\s+", "", text)


def generate(seed: dict, n: int, rng: random.Random,
             mix_pool: list[dict] | None = None, mix_rate: float = 0.18) -> list[str]:
    mix_pool = mix_pool if mix_pool is not None else []
    return [generate_one(seed, rng, mix_pool, mix_rate) for _ in range(n)]
