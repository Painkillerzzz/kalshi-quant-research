"""天气线的结算标签与数值目标，写成共享入口的标签表。只供切分、训练与评分，特征构建与推理不得导入。"""

from collections.abc import Iterable

from kqr.catalog.settlements import Settlement
from kqr.data.hindsight import LabelRow, TargetRow
from kqr.models.weather_high import facts
from kqr.weather import dataset
from kqr.weather.config import Study
from kqr.weather.sources import Sources

TARGET = "daily_high"
SOURCES = ("contract",)  # 结果与最终值都出自交易所的目录页与生命周期推送


def rows(s: Study, src: Sources, samples: Iterable[dataset.Sample]) -> tuple[list[LabelRow], list[TargetRow]]:
    """截止之前收到的每一版结算。没有可用合约的事件不知道适用哪种结算制度，不写。

    同一站日的各次决策可能看到不同的市场，逐市场取全部决策所见的合集，与配置里决策时刻的次序无关。
    结算时刻与它是否只到秒都照结算表写，不从数值推断。数值目标取交易所最终值，不以分桶、观测或日报倒推。
    """
    days: dict[tuple, list[dataset.Sample]] = {}
    for x in samples:
        if x.layer == dataset.FORWARD and x.event:
            days.setdefault((x.place.station, x.day), []).append(x)
    labels, targets = [], []
    for _, found in sorted(days.items()):
        found.sort(key=lambda x: x.decision_ns)
        for t in sorted({m.ticker for x in found for m in x.event.markets}):
            seen = [x for x in found if t in {m.ticker for m in x.event.markets}]
            labels += _versions(seen, t, [y for y in src.settlements.history(s.environment, t) if y.available_at_ns < s.data_until_ns])
        targets += _targets(s, src, found)
    return labels, targets


def _versions(seen: list[dataset.Sample], ticker: str, found: list[Settlement]) -> list[LabelRow]:
    """同一修订内按收到先后编号；内容没有变化的不另写一行。seen 为见到该市场的各次决策，结算制度取修订首次收到时最近一次决策所见的合约。"""
    out: list[LabelRow] = []
    for y in found:
        last = out[-1] if out and out[-1].revision == y.revision else None
        e, bad = _latest(seen, y.available_at_ns), y.reason is not None or y.result is None
        row = LabelRow(
            e.environment, e.event_ticker, ticker, y.revision, last.regime if last else e.regime, None if bad else y.result, None if bad else y.yes_value_e4, y.final_value or None, None if bad else y.settled_at_ns, (y.evidence_id,), y.tier, y.available_at_ns,
            reason=y.reason or ("result_not_published" if bad else None), observation=last.observation + 1 if last else 0, settled_at_coarse=not bad and y.settled_at_coarse,
        )  # fmt: skip
        if last is None or _content(row) != _content(last):
            out.append(row)
    return out


def _latest(seen: list[dataset.Sample], at: int) -> facts.Event:
    return next((x.event for x in reversed(seen) if x.decision_ns <= at), seen[0].event)


def _content(r: LabelRow) -> tuple:
    return r.result, r.yes_value_e4, r.final_value_raw, r.settled_at_ns, r.settled_at_coarse, r.reason


def _targets(s: Study, src: Sources, found: list[dataset.Sample]) -> list[TargetRow]:
    """逐个时刻判定，取值或停用原因改变即为新的一版，因此按任一时刻回读都等于截至那时重建。从未有过数值的不写。

    每个时刻只看那时已经发生的决策所见的市场，判定矛盾与训练筛选用同一个函数。
    """
    tickers, out = sorted({m.ticker for x in found for m in x.event.markets}), []
    times = {at for t in tickers for at in src.settlements.moments(s.environment, t)} | {x.decision_ns for x in found}
    for at in sorted(t for t in times if t < s.data_until_ns):
        past = [x for x in found if x.decision_ns <= at]
        value, evidence, reason = _state(s, src, past, at) if past else (None, (), None)
        if (value, reason) != ((out[-1].value_raw, out[-1].reason) if out else (None, reason)):
            e = past[-1].event
            out.append(TargetRow(e.environment, ("station_day", e.station.code, e.day.isoformat()), TARGET, len(out), value, "degF", evidence, "V1", at, reason=reason))
    return out


def _state(s: Study, src: Sources, past: list[dataset.Sample], at: int) -> tuple[str | None, tuple[str, ...], str | None]:
    """届时的最终值与证据，或没有数值的原因与证据。"""
    why = dataset._contradiction(s, src, past, at)
    known = [] if why else [y.day for y in dataset._settled(s, src, past, at).values()]
    if day := next((d for d in known if d.kind in ("whole", "gap")), None):
        return day.value, (day.evidence_id,), None
    rows = [e for t in sorted({m.ticker for x in past for m in x.event.markets}) if (e := dataset._settlement(s, src, t, at))]
    bad = [e for e in rows if e["reason"]] or rows
    return None, tuple(dict.fromkeys(e["evidence"] for e in bad)), why or ("abnormal_settlement" if any(d.kind == "abnormal" for d in known) else "no_numeric_value" if known else "label_incomplete")
