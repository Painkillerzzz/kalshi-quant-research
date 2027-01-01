"""由结算表得出标签行。只供写标签库，禁用范围与 hindsight 相同。

修订号沿用结算表，同一修订内的各次观测依次编号。每行的证据含得出结果的那条、其后补齐字段的各条，以及证明事件归属的目录页。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from kqr.catalog.markets import PageError, market_rows
from kqr.catalog.settlements import Settlement, SettlementTable
from kqr.data.hindsight import LabelRow, history


@dataclass(frozen=True)
class _Event:
    ticker: str
    evidence_id: str
    known_at_ns: int


def _events(records: Iterable[dict], environment: str, wanted: set[str]) -> tuple[dict[str, _Event], set[str]]:
    """({合约: 最早证明其事件的现行目录页}, 各页说法不一的合约)。历史接口的页没有当时可见的证据，只用来发现矛盾。"""
    first, said = {}, {}
    for r in sorted((r for r in records if r["kind"] == "rest_page" and r["environment"] == environment and r["path"] in ("/markets", "/historical/markets")), key=lambda r: (r["received_at_ns"], r["ingest_seq"], r["raw_ref"])):
        try:
            rows, _ = market_rows(r["raw"])
        except PageError:
            continue
        for row in rows:
            ticker, event = row["ticker"], row.get("event_ticker")
            if ticker not in wanted or not isinstance(event, str) or not event:
                continue
            said.setdefault(ticker, set()).add(event)
            if r["path"] == "/markets":
                first.setdefault(ticker, _Event(event, r["raw_ref"], r["received_at_ns"]))
    return first, {t for t, events in said.items() if len(events) > 1}


def label_rows(table: SettlementTable, records: Iterable[dict], environment: str, tickers: Iterable[str], *, regime: str, assumed_delay_ns: int) -> tuple[tuple[LabelRow, ...], dict[str, str]]:
    """(标签行, {合约: 没有写行或略去回补的原因})。records 为建表所用的同一批记录。

    生命周期帧不带事件代码，归属只认现行目录页，不由合约代码推断；页来得比帧晚的，那一行到收到该页时才可知。
    历史接口回补的一律为 V3，没有可见时刻，假定时刻为结算时刻加 assumed_delay_ns，仅供探索。已有前向记录时，回补只能补齐它，与它相左的略去并写明。
    """
    tickers = tuple(dict.fromkeys(tickers))
    events, unclear = _events(records, environment, set(tickers))
    out, left = [], {}
    for t in tickers:
        try:
            if t in unclear:
                raise _Left("event_conflict")
            rows = _forward(table.history(environment, t), events.get(t), regime)
            for s in table.unproven(environment, t):
                if s.settled_at_ns is None:
                    left[t] = "no_settlement_time"
                elif (new := _backfilled(rows, s, regime, assumed_delay_ns)) is None:
                    left[t] = "backfill_disagrees"
                else:
                    rows.append(new)
            if not rows and t not in left:
                raise _Left("no_result")
            out += rows
        except _Left as e:
            left[t] = str(e)
    return tuple(out), left


class _Left(Exception):
    pass


def _row(s: Settlement, event: str, regime: str, **kw) -> LabelRow:
    return LabelRow(s.environment, event, s.ticker, regime=regime, result=s.result, yes_value_e4=s.yes_value_e4, final_value_raw=s.final_value, settled_at_ns=s.settled_at_ns, tier=s.tier, reason=s.reason, settled_at_coarse=s.settled_at_coarse, **kw)


def _forward(known: tuple[Settlement, ...], event: _Event | None, regime: str) -> list[LabelRow]:
    if known and event is None:
        raise _Left("event_unproven")
    out, cited = [], []
    for s in known:
        again = bool(out) and out[-1].revision == s.revision
        cited = [*cited, s.evidence_id] if again else [s.evidence_id]
        evidence = tuple(dict.fromkeys((*cited, event.evidence_id)))
        out.append(_row(s, event.ticker, regime, revision=s.revision, observation=out[-1].observation + 1 if again else 0, evidence_ids=evidence, available_at_ns=max(s.available_at_ns, event.known_at_ns)))
    return out


def _backfilled(rows: list[LabelRow], s: Settlement, regime: str, delay_ns: int) -> LabelRow | None:
    """接在最后一行之后的 V3 行。能作同一修订的补齐就补；不能的，只有此前全是回补时才另立修订。"""
    make: Callable[..., LabelRow] = lambda revision, observation: _row(s, s.event_ticker, regime, revision=revision, observation=observation, evidence_ids=(s.evidence_id,), available_at_ns=None, assumed_at_ns=s.settled_at_ns + delay_ns)  # noqa: E731
    if not rows:
        return make(0, 0)
    last = rows[-1]
    new = make(last.revision, last.observation + 1)
    try:
        history([*rows, new])
        return new
    except ValueError:
        return replace(new, revision=last.revision + 1, observation=0) if all(r.tier == "V3" for r in rows) else None
