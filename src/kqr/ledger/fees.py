"""费用、余额对齐与订单累积器。规则与手算样例见 docs/replay-and-ledger.md 第 4 节。"""

from dataclasses import dataclass
from decimal import Context, Decimal, Inexact, InvalidOperation
from fractions import Fraction
from math import ceil
from re import compile as pattern

from .types import ONE_E4, FeeTerms

ROUNDING_RULE = "order_accumulator_v1"
_MAKER_FEE_TYPES = {"quadratic", "quadratic_with_maker_fees"}
_DECIMAL = pattern(r"[0-9]{1,4}(\.[0-9]{1,12})?")
_EXACT = Context(prec=64, traps=[Inexact, InvalidOperation])  # 乘积不得舍入，也不受调用处的精度影响


class FeeUnknown(ValueError):
    """不知道该收多少。不得当作零。"""


@dataclass(frozen=True)
class Charge:
    model_fee_e6: Fraction
    trade_fee_e6: int
    rounding_e6: int
    rebate_e6: int
    cash_e6: int
    accumulator_e6: int

    @property
    def net_fee_e6(self) -> int:
        return self.trade_fee_e6 + self.rounding_e6 - self.rebate_e6


def rate(terms: FeeTerms, role: str) -> Fraction:
    text = terms.taker_rate if role == "taker" else terms.maker_rate
    if text is None:
        raise FeeUnknown(f"{terms.fee_version_id} 没有 {role} 费率")
    return Fraction(text)


def model_fee(k: Fraction, yes_price_e4: int, count_e2: int) -> Fraction:
    """k × C × P × (1 − P)，单位 e6，未取整。两边价格互补，结果相同。"""
    return k * count_e2 * yes_price_e4 * (ONE_E4 - yes_price_e4) / ONE_E4


def charge(terms: FeeTerms, role: str, yes_price_e4: int, count_e2: int, revenue_e6: int, accumulator_e6: int, precision_e6: int) -> Charge:
    """一笔成交的费用与现金变动。`revenue_e6` 付出为负；`accumulator_e6` 是同一订单此前的结转。"""
    model = model_fee(rate(terms, role), yes_price_e4, count_e2)
    fee = ceil(model)
    aligned = (revenue_e6 - fee) // precision_e6 * precision_e6
    rounding = revenue_e6 - fee - aligned
    carried = accumulator_e6 + rounding
    rebate = min(carried, fee + rounding) // precision_e6 * precision_e6
    return Charge(model, fee, rounding, rebate, aligned + rebate, carried - rebate)


def _decimal(text) -> bool:
    """只收非负的普通十进制文本，整数至多 4 位、小数至多 12 位，与费率表可给出的范围一致。浮点数转成十进制后不再是所写的数。"""
    return isinstance(text, str) and _DECIMAL.fullmatch(text) is not None


def terms_from_version(version, precision_e6: int) -> FeeTerms:
    """把合约目录的费率版本转为账本用的费率。不认识的费用类型与舍入规则一律视为未知，系数或乘数格式不合约定则报错。"""
    texts = (version.taker_coefficient, version.maker_coefficient, version.multiplier)
    if not all(map(_decimal, texts)) or not (version.maker_multiplier is None or _decimal(version.maker_multiplier)):
        raise ValueError(f"费率版本 {version.fee_version_id} 的系数或乘数不是普通十进制文本")
    if version.fee_type not in _MAKER_FEE_TYPES or version.rounding_rule != ROUNDING_RULE:
        raise FeeUnknown(f"{version.fee_version_id}: {version.fee_type} / {version.rounding_rule}")

    if version.account_precision_e6 not in (None, precision_e6):
        raise FeeUnknown(f"{version.fee_version_id}: 账户精度 {version.account_precision_e6} 与账本 {precision_e6} 不符")

    def product(coefficient, multiplier):
        if multiplier is None:
            return None
        return format(_EXACT.multiply(Decimal(coefficient), Decimal(multiplier)), "f")

    return FeeTerms(
        version.fee_version_id, product(version.taker_coefficient, version.multiplier),
        product(version.maker_coefficient, version.maker_multiplier),
        version.effective_from_ns, version.effective_to_ns, version.status,
    )


def terms_over(lookup, start_ns: int, end_ns: int) -> tuple[FeeTerms, ...]:
    """沿生效区间逐段查出 [start, end] 的全部费率。中间任何一段未知即返回空。"""
    out, at = [], start_ns
    while True:
        terms = lookup(at)
        if terms is None or not terms.covers(at):
            return ()
        out.append(terms)
        if terms.effective_to_ns is None or terms.effective_to_ns > end_ns:
            return tuple(out)
        at = terms.effective_to_ns


@dataclass(frozen=True)
class FeeSegment:
    """一段费率与证明它的公告，出自同一次查询。"""

    terms: FeeTerms
    evidence_id: str
    available_at_ns: int  # 该公告何时为本系统所知
    decided_at_ns: int  # 查询所用的决策时刻
    status_reason: str | None  # scenario 的原因
    tier: str  # V1 实测或 V2 可证

    def evidence(self, used_for: str, ref: str, intent_id: str, fee_environment: str) -> dict:
        """一次使用的依据，写入运行记录；研究导出按同一格式重新得出并比较。"""
        t = self.terms
        return {
            "used_for": used_for, "ref": ref, "intent_id": intent_id,
            "fee_version_id": t.fee_version_id, "taker_rate": t.taker_rate, "maker_rate": t.maker_rate,
            "effective_from_ns": t.effective_from_ns, "effective_to_ns": t.effective_to_ns, "status": t.status,
            "status_reason": self.status_reason, "evidence_id": self.evidence_id, "tier": self.tier, "fee_environment": fee_environment,
            "available_at_ns": self.available_at_ns, "known_as_of_ns": self.decided_at_ns,
        }  # fmt: skip


def _sound(answer, series: str, event: str, at: int, decided_at_ns: int) -> None:
    """答案须有证据、可见时间可证且不晚于决策、对象与时刻相符。不符是查询方的错误，直接报错，不当作未知。环境不在答案中，由查询方按所传环境保证，这里没有核对。"""
    v, known = answer.value, answer.available_at_ns
    wrong = None
    if not isinstance(answer.evidence_id, str) or not answer.evidence_id:
        wrong = "没有公告证据"
    elif answer.tier not in ("V1", "V2"):  # V3 没有可证的可见时间，所带时刻不可信
        wrong = f"可见档位不可信: {answer.tier!r}"
    elif type(known) is not int or not 0 <= known <= decided_at_ns:
        wrong = f"决策时尚不可知: {known} / {decided_at_ns}"
    elif v is None or (v.scope, v.scope_ticker) not in (("series", series), ("event", event)):
        wrong = "不是所问的系列或事件"
    elif v.status not in ("verified", "scenario"):
        wrong = f"状态不认识: {v.status!r}"
    elif v.effective_from_ns > at or v.effective_to_ns is not None and v.effective_to_ns <= at:
        wrong = f"生效区间不含所问时刻 {at}"
    if wrong:
        raise ValueError(f"费率答案不合约定，{wrong}")


def fee_segments_as_of(query, environment: str, series: str, event: str, start_ns: int, end_ns: int, decided_at_ns: int, precision_e6: int) -> tuple[FeeSegment, ...]:
    """按决策时刻已公布的公告，从合约目录（`FeeQuery`）查出 [start, end] 的费率及证据。任何一段查不到、有冲突或不认识即返回空，答案不合约定则报错。"""
    out: list[FeeSegment] = []

    def lookup(at):
        answer = query.fee_as_of(environment, series, event, at, decided_at_ns)
        if answer.reason:
            return None
        _sound(answer, series, event, at, decided_at_ns)
        terms = terms_from_version(answer.value, precision_e6)
        out.append(FeeSegment(terms, answer.evidence_id, answer.available_at_ns, decided_at_ns, answer.value.status_reason, answer.tier))
        return terms

    try:
        return tuple(out) if terms_over(lookup, start_ns, end_ns) else ()
    except FeeUnknown:
        return ()


def terms_as_of(query, environment: str, series: str, event: str, start_ns: int, end_ns: int, decided_at_ns: int, precision_e6: int) -> tuple[FeeTerms, ...]:
    """同 `fee_segments_as_of`，只取费率，供报价与预留使用。"""
    return tuple(s.terms for s in fee_segments_as_of(query, environment, series, event, start_ns, end_ns, decided_at_ns, precision_e6))


def covers_window(terms: tuple[FeeTerms, ...], start_ns: int, end_ns: int) -> bool:
    """各段须首尾相接覆盖整段时间。互相重叠时不知该用哪一段，同样视为未知。"""
    ordered = sorted(terms, key=lambda t: t.effective_from_ns)
    if any(a.effective_to_ns is None or a.effective_to_ns > b.effective_from_ns for a, b in zip(ordered, ordered[1:])):
        return False
    return bool(terms) and terms_over(lambda t: next((x for x in terms if x.covers(t)), None), start_ns, end_ns) != ()
