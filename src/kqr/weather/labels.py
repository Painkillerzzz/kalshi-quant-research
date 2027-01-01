"""天气线的结算标签与数值目标，写成共享入口的标签表。只供切分、训练与评分，特征构建与推理不得导入。"""

from collections.abc import Iterable

from kqr.catalog.settlements import Settlement
from kqr.data.hindsight import LabelRow, TargetRow
from kqr.models.weather_high import facts
from kqr.models.weather_high import model as core
from kqr.weather import dataset
from kqr.weather.config import Study
from kqr.weather.sources import Sources

TARGET = "daily_high"
SOURCES = ("contract",)  # 结果与最终值都出自交易所的目录页与生命周期推送


def rows(s: Study, src: Sources, samples: Iterable[dataset.Sample]) -> tuple[list[LabelRow], list[TargetRow]]:
    """截止之前收到的每一版结算。没有可用合约的事件不知道适用哪种结算制度，不写。

    结算时刻与它是否只到秒都照结算表写，不从数值推断。数值目标取交易所最终值，不以分桶、观测或日报倒推。
    """
    events = {x.event.event_ticker: x.event for x in samples if x.layer == dataset.FORWARD and x.event}
    labels, targets = [], []
    for e in events.values():
        known = {m.ticker: [x for x in src.settlements.history(s.environment, m.ticker) if x.available_at_ns < s.data_until_ns] for m in e.markets}
        for found in known.values():
            labels += _versions(e, found)
        targets += _targets(s, src, e, sorted({x.available_at_ns for found in known.values() for x in found}))
    return labels, targets


def _versions(e: facts.Event, found: list[Settlement]) -> list[LabelRow]:
    """同一修订内按收到先后编号；内容没有变化的不另写一行。"""
    out: list[LabelRow] = []
    for x in found:
        last = out[-1] if out else None
        bad = x.reason is not None or x.result is None
        row = LabelRow(
            e.environment, e.event_ticker, x.ticker, x.revision, e.regime, None if bad else x.result, None if bad else x.yes_value_e4, x.final_value or None, None if bad else x.settled_at_ns, (x.evidence_id,), x.tier, x.available_at_ns,
            reason=x.reason or ("result_not_published" if bad else None), observation=last.observation + 1 if last and last.revision == x.revision else 0, settled_at_coarse=not bad and x.settled_at_coarse,
        )  # fmt: skip
        if last is None or (row.revision, *_content(row)) != (last.revision, *_content(last)):
            out.append(row)
    return out


def _content(r: LabelRow) -> tuple:
    return r.result, r.yes_value_e4, r.final_value_raw, r.settled_at_ns, r.settled_at_coarse, r.reason


def _targets(s: Study, src: Sources, e: facts.Event, times: list[int]) -> list[TargetRow]:
    """最终值每次改变为一版。最后已被撤回或不再是数值的，不留目标。"""
    out: list[TargetRow] = []
    found = core.Absent("unsettled")
    for at in times:
        found = facts.label(e, [src.settlements.known_at(s.environment, m.ticker, at) for m in e.markets])
        if not _numeric(found) or out and out[-1].value_raw == found.day.value:
            continue
        out.append(TargetRow(e.environment, ("station_day", e.station.code, e.day.isoformat()), TARGET, len(out), found.day.value, "degF", (found.day.evidence_id,), found.day.tier, at))
    return out if _numeric(found) else []


def _numeric(x: facts.Labels | core.Absent) -> bool:
    return not isinstance(x, core.Absent) and x.day.kind in ("whole", "gap")
