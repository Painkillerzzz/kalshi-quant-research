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


def _events(records: Iterable[dict], environment: str, wanted: set[str]) -> tuple[dict[str, _Event], dict[str, _Event]]:
    """({合约: 最早证明其事件的现行目录页}, {合约: 最早与此前说法不一的页})。历史接口的页没有当时可见的证据，不用来证明归属，只用来发现矛盾。"""
    first, said, clash = {}, {}, {}
    for r in sorted((r for r in records if r["kind"] == "rest_page" and r["environment"] == environment and r["path"] in ("/markets", "/historical/markets")), key=lambda r: (r["received_at_ns"], r["ingest_seq"], r["raw_ref"])):
        try:
            rows, _ = market_rows(r["raw"])
        except PageError:
            continue
        for row in rows:
            ticker, event = row["ticker"], row.get("event_ticker")
            if ticker not in wanted or not isinstance(event, str) or not event:
                continue
            page = _Event(event, r["raw_ref"], r["received_at_ns"])
            if said.setdefault(ticker, event) != event:
                clash.setdefault(ticker, page)
            if r["path"] == "/markets":
                first.setdefault(ticker, page)
    return first, clash


def label_rows(table: SettlementTable, records: Iterable[dict], environment: str, tickers: Iterable[str], *, regime: str, assumed_delay_ns: int) -> tuple[tuple[LabelRow, ...], dict[str, str]]:
    """(标签行, {合约: 没有写行、停用或略去回补的原因})。records 为建表所用的同一批记录。

    生命周期帧不带事件代码，归属只认现行目录页，不由合约代码推断；页来得比帧晚的，那一行到收到该页时才可知。
    各页对归属说法不一的，自收到矛盾的那一页起停用，另立一条没有结果的修订；此前已可知的行不变。此前没有可知结果的不写行。
    历史接口回补的一律为 V3，没有可见时刻，假定时刻为结算时刻加 assumed_delay_ns，仅供探索。已有前向记录时，回补只能补齐它，与它相左的略去并写明。
    先核对双方已有的内容，再看有没有结算时刻：没有时刻的回补不写行，但与已知内容相左的照样写明。
    """
    tickers = tuple(dict.fromkeys(tickers))
    events, clashes = _events(records, environment, set(tickers))
    out, left = [], {}
    for t in tickers:
        known = table.history(environment, t)
        if clash := clashes.get(t):
            left[t] = "event_conflict"
            out += _stopped(_forward(known, events[t], regime), clash) if t in events else []
            continue
        if known and t not in events:
            left[t] = "event_unproven"
            continue
        rows = _forward(known, events.get(t), regime)
        for s in table.unproven(environment, t):
            new = _backfilled(rows, s, regime, assumed_delay_ns)
            if new is None:
                left[t] = "backfill_disagrees"
            elif s.settled_at_ns is None:
                left.setdefault(t, "no_settlement_time")
            else:
                rows.append(new)
        if not rows:
            left.setdefault(t, "no_result")
        out += rows
    return tuple(out), left


def standing(rows: Iterable[LabelRow], left: str | None) -> tuple[str, str | None]:
    """一个合约的标签现状与证据等级，由 label_rows 的结果得出，不含结果本身。只有 usable 可作标签。

    等级取最新修订中最先给出结算时刻的那一行：前向记录自己就有时刻的，不因另有回补而降级。
    """
    rows = history(rows)
    last = rows[-1] if rows else None
    if left in ("event_conflict", "event_unproven", "backfill_disagrees"):
        return left, last and last.tier
    if last is None:
        return ("not_final", "V3") if left == "no_settlement_time" else ("not_settled", None)
    if last.result is None:
        return last.reason, last.tier
    dated = next((r for r in rows if r.revision == last.revision and r.settled_at_ns is not None), None)
    return ("not_final", last.tier) if dated is None else ("scalar" if last.result == "scalar" else "usable", dated.tier)


def _row(s: Settlement, event: str, regime: str, **kw) -> LabelRow:
    return LabelRow(s.environment, event, s.ticker, regime=regime, result=s.result, yes_value_e4=s.yes_value_e4, final_value_raw=s.final_value, settled_at_ns=s.settled_at_ns, tier=s.tier, reason=s.reason, settled_at_coarse=s.settled_at_coarse, **kw)


def _forward(known: tuple[Settlement, ...], event: _Event | None, regime: str) -> list[LabelRow]:
    out, cited = [], []
    for s in known:
        again = bool(out) and out[-1].revision == s.revision
        cited = [*cited, s.evidence_id] if again else [s.evidence_id]
        evidence = tuple(dict.fromkeys((*cited, event.evidence_id)))
        out.append(_row(s, event.ticker, regime, revision=s.revision, observation=out[-1].observation + 1 if again else 0, evidence_ids=evidence, available_at_ns=max(s.available_at_ns, event.known_at_ns)))
    return out


def _stopped(rows: list[LabelRow], clash: _Event) -> list[LabelRow]:
    kept = [r for r in rows if r.available_at_ns < clash.known_at_ns]
    if not kept:
        return []
    last = kept[-1]
    return [*kept, LabelRow(last.environment, last.event_ticker, last.ticker, last.revision + 1, last.regime, None, None, None, None, (clash.evidence_id,), "V1", clash.known_at_ns, reason="event_conflict")]


def _backfilled(rows: list[LabelRow], s: Settlement, regime: str, delay_ns: int) -> LabelRow | None:
    """接在最后一行之后的 V3 行，与已有内容相左的为空。能作同一修订的补齐就补；不能的，只有此前全是回补、且它有结算时刻时才另立修订。

    没有结算时刻的只用来核对，假定时刻借用最后一行的，调用方不写它。
    """
    assumed = rows[-1].known_at_ns(exploratory=True) if s.settled_at_ns is None and rows else (s.settled_at_ns or 0) + delay_ns
    make: Callable[..., LabelRow] = lambda revision, observation: _row(s, s.event_ticker, regime, revision=revision, observation=observation, evidence_ids=(s.evidence_id,), available_at_ns=None, assumed_at_ns=assumed)  # noqa: E731
    if not rows:
        return make(0, 0)
    last = rows[-1]
    new = make(last.revision, last.observation + 1)
    try:
        history([*rows, new])
        return new
    except ValueError:
        return replace(new, revision=last.revision + 1, observation=0) if s.settled_at_ns is not None and all(r.tier == "V3" for r in rows) else None
