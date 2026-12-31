"""规则模板：去掉每期都变的日期、时刻与行权价，剩下的就是规则含义。

只替换能在结构化字段中找到对应值的文字，找不到的原样保留，因此未知改动必然产生新指纹：宁可多审一次。
"""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from kqr.catalog.types import DailyHighRule
from kqr.core.canonical import digest, utc_ns

EASTERN = ZoneInfo("America/New_York")  # 规则文本与事件代码都用美国东部时间
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
EVENT_DATE = re.compile(rf"-(\d\d)({'|'.join(MONTHS)})(\d\d)(\d{{4}})?$")
COMPARISONS = {"greater_or_equal": r"\bis at least\b", "less_or_equal": r"\bis at most\b", "greater": r"\bis greater than\b", "less": r"\bis less than\b", "between": r"\bis between\b"}
UNPARSED = "unparsed"


class DefinitionInvalid(ValueError):
    """必需字段缺失或含义未知，该合约不供策略使用。"""


@dataclass(frozen=True)
class Template:
    """前六项构成指纹，与 rule_template 合同一致。其余由同一文本解析得出，供定义使用。"""

    normalized_rule: str
    settlement_sources: tuple[str, ...]
    station_or_index: str
    observation_window: str
    comparison: str
    payout_model: str
    strike_unit: str
    market_day: str | None

    @property
    def fingerprint(self) -> str:
        return digest({k: list(v) if isinstance(v, tuple) else v for k, v in self.meaning.items()})

    @property
    def meaning(self) -> dict:
        names = ("normalized_rule", "settlement_sources", "station_or_index", "observation_window", "comparison", "payout_model")
        return {n: getattr(self, n) for n in names}


def plain(value, name: str = "行权价") -> str | None:
    """JSON 数字转规范化十进制文本。60000 与 60000.00 是同一行权价，原文由证据引用追溯。"""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)) or not Decimal(value).is_finite():
        raise DefinitionInvalid(f"{name} 不是数字")
    text = format(Decimal(value), "f")
    text = text.rstrip("0").rstrip(".") if "." in text else text
    return "0" if text == "-0" else text


def template(market: dict, series: dict) -> Template:
    primary = _text(market, "rules_primary")
    sources = series.get("settlement_sources")
    if not isinstance(sources, list) or not sources or not all(isinstance(s, dict) and isinstance(s.get("name"), str) and s["name"] for s in sources):
        raise DefinitionInvalid("缺少结算源")
    others = [market.get(k) or "" for k in ("rules_secondary", "early_close_condition")]
    if not all(isinstance(x, str) for x in others):
        raise DefinitionInvalid("规则文本不是文字")
    day, scheduled = _event_date(market.get("event_ticker"))
    times = _time_phrases(market, scheduled)
    primary, *others = (_replace_dates(_replace(t, times), day) for t in (primary, *others))
    primary = _replace_strikes(primary, market)
    comparison, station = _comparison(primary, market.get("strike_type")), _station(primary)
    return Template(
        "\n---\n".join((primary, *others)), tuple(s["name"] for s in sources), station, _window(primary), comparison, _payout(market),
        "degF" if "fahrenheit" in primary else "USD" if station == "BRTI" else "unknown", day.isoformat() if day and not scheduled else None,
    )  # fmt: skip


def _text(row: dict, name: str) -> str:
    if not isinstance(row.get(name), str) or not row[name].strip():
        raise DefinitionInvalid(f"缺少 {name}")
    return row[name]


def _event_date(event: str | None) -> tuple[date | None, datetime | None]:
    """事件代码末尾的日期，带四位数字时为东部时间的原定收盘时刻。提前收盘会改 close_time，但不改规则所指的时刻。"""
    m = EVENT_DATE.search(event) if isinstance(event, str) else None
    if not m:
        return None, None
    try:
        day = date(2000 + int(m[1]), MONTHS.index(m[2]) + 1, int(m[3]))
        return day, datetime(day.year, day.month, day.day, int(m[4][:2]), int(m[4][2:]), tzinfo=EASTERN) if m[4] else None
    except ValueError:
        return None, None


def _days(d: date) -> list[str]:
    names = {f"{d:%B}", f"{d:%b}", "Sept" if d.month == 9 else f"{d:%b}"}
    return [f"{n} {n_day}, {d.year}" for n in names for n_day in {str(d.day), f"{d.day:02}"}]


def _time_phrases(market: dict, scheduled: datetime | None) -> dict[str, str]:
    out = {}
    try:
        opened, closed = (datetime.fromtimestamp(utc_ns(market[k]) // 10**9, UTC).astimezone(EASTERN) for k in ("open_time", "close_time"))
    except (KeyError, TypeError, ValueError):
        raise DefinitionInvalid("开闭市时间不合法") from None
    for label, t in (("{open_time}", opened), ("{close_time}", scheduled or closed)):
        for day in _days(t.date()):
            out[f"{t.hour % 12 or 12}:{t:%M} {t:%p} {t:%Z} on {day}"] = label
    return out


def _replace(text: str, phrases: dict[str, str]) -> str:
    for phrase in sorted(phrases, key=len, reverse=True):
        text = re.sub(rf"(?<![\d:]){re.escape(phrase)}(?!\d)", phrases[phrase], text)
    return text


def _replace_dates(text: str, day: date | None) -> str:
    return _replace(text, dict.fromkeys(_days(day), "{market_day}")) if day else text


def _replace_strikes(text: str, market: dict) -> str:
    """只在主规则中替换：补充条款里的钟点可能恰与行权价同数。"""
    lo, hi = plain(market.get("floor_strike")), plain(market.get("cap_strike"))
    if lo is not None and hi is not None:
        text = re.sub(rf"(?<![\d.\-]){re.escape(lo)}(-| and ){re.escape(hi)}(?![\d.:]*\d)", r"{floor}\1{cap}", text)
    for value, label in ((lo, "{floor}"), (hi, "{cap}")):
        if value is not None:
            zeros = "0*" if "." in value else r"(?:\.0+)?"
            text = re.sub(rf"(?<![\d.,:\-]){re.escape(value)}{zeros}(?![\d.,:]*\d)", label, text)
    return text


def _comparison(text: str, declared) -> str:
    """以文本为准；来源同时给出 strike_type 时两者必须一致。行权价待定期间来源可能不给。"""
    if declared is not None and not isinstance(declared, str):
        raise DefinitionInvalid("行权方式不是文字")
    found = [k for k, pattern in COMPARISONS.items() if re.search(pattern, text)]
    said = found[0] if len(found) == 1 else UNPARSED
    return said if declared in (None, "", said) else f"contradicts:{said}/{declared}"


def _station(text: str) -> str:
    found = set(re.findall(r"\((CLI[A-Z]{3})\)|\b(BRTI)\b", text))
    return "".join(found.pop()) if len(found) == 1 else UNPARSED


def _window(text: str) -> str:
    if len(re.findall(r"average of the sixty seconds of [^{}]*?before \{(?:close|open)_time\}", text)) == 2:
        return "60s average before close_time versus open_time"
    if len(re.findall(r"average of the sixty seconds of [^{}]*?before \{close_time\}", text)) == 1:
        return "60s average before close_time"
    return "market_day" if "temperature recorded" in text and "{market_day}" in text else UNPARSED


def _payout(market: dict) -> str:
    kind, bounds = market.get("market_type"), market.get("settlement_bounds_type", "default")
    if kind == "scalar":
        return "scalar"
    if kind != "binary" or market.get("notional_value_dollars") != "1.0000" or bounds not in ("default", "floor"):
        raise DefinitionInvalid("支付方式未知")
    return "floor" if bounds == "floor" else "binary_1usd"


def settles_yes(comparison: str, floor: str | None, cap: str | None, value: Decimal) -> bool:
    """最终值是否满足 YES 条件。不处理异常结算，也不替来源取整。"""
    need = {"greater": (True, False), "greater_or_equal": (True, False), "less": (False, True), "less_or_equal": (False, True), "between": (True, True)}.get(comparison)
    if need != (floor is not None, cap is not None):
        raise ValueError("比较方式未知，或行权价与之不符")
    lo, hi = (Decimal(x) if x is not None else None for x in (floor, cap))
    return {"greater": lambda: value > lo, "greater_or_equal": lambda: value >= lo, "less": lambda: value < hi, "less_or_equal": lambda: value <= hi,
            "between": lambda: lo <= value <= hi}[comparison]()  # fmt: skip


def climate_window(rule: DailyHighRule, market_day: str) -> tuple[int, int]:
    """观测日的 [起, 止) 纳秒，按当地标准时间，夏令时期间不变。日界为假设，见 rule.day_boundary。"""
    start = datetime.combine(date.fromisoformat(market_day), datetime.min.time(), UTC) - timedelta(seconds=rule.standard_utc_offset_s)
    begin = int(start.timestamp()) * 10**9
    return begin, begin + 86400 * 10**9
