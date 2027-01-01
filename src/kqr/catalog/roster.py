"""某系列有哪些市场、这份名单当时是否完整。

成员只进不出：见过的市场一律留下，映射未批准、有争议、读不出的也在内，由使用方按原因处理。
完整与否只看一次目录查询是否从首页接到末页，不由成员推断。
"""

from kqr.catalog.types import CatalogEvent
from kqr.core.visibility import Fact, FactTable

NS = 10**9


class Sightings:
    """按收到次序喂入。各处时刻都是收到时刻。"""

    def __init__(self):
        self._members: dict[tuple, dict[str, list]] = {}  # (环境, 系列) → 合约 → [首次见到, 证据, 归属可证的时刻, 归属不可证的原因]
        self._events: dict[tuple, dict[str, tuple[int, str]]] = {}  # (环境, 系列) → 事件 → (首次见到, 证据)
        self._open: dict[tuple, dict] = {}  # 尚未走完的翻页
        self._tried: dict[tuple, int] = {}
        self._listings: list[Fact] = []

    def market(self, rec: dict, series: str, ticker: str, doubt: str | None = None) -> None:
        now = rec["received_at_ns"]
        m = self._members.setdefault((rec["environment"], series), {}).setdefault(ticker, [now, rec["raw_ref"], None, doubt])
        if doubt is None and m[2] is None:
            m[2] = now

    def event(self, rec: dict, series: str, event: str) -> None:
        self._events.setdefault((rec["environment"], series), {}).setdefault(event, (rec["received_at_ns"], rec["raw_ref"]))

    def page(self, rec: dict, tickers: list[str], following) -> None:
        """只有按系列、至多以收盘时刻为下限的查询能列全。带其他条件的页只提供成员。"""
        params = {k: v for k, v in rec["params"].items() if v is not None}
        cursor, series, floor, now = params.pop("cursor", None) or None, params.get("series_ticker"), params.get("min_close_ts"), rec["received_at_ns"]
        if not isinstance(series, str) or not series or set(params) - {"series_ticker", "limit", "min_close_ts"} or type(floor) not in (int, type(None)):
            return
        entity = (rec["environment"], series)
        self._tried.setdefault(entity, now)
        key = (*entity, rec.get("run_id"), floor, params.get("limit"))
        chain = self._open.pop(key, None)
        if cursor is None:
            asked = rec.get("requested_at_ns")
            chain = {"at": now if asked is None else min(asked, now), "refs": [], "tickers": [], "cursors": set()}
        elif chain is None or chain["next"] != cursor or chain["tickers"] and chain["tickers"][0] in tickers:
            return  # 接不上；或游标失效，服务端又给了首页
        chain["refs"].append(rec["raw_ref"])
        chain["tickers"] += tickers
        if not isinstance(following, str) or following in chain["cursors"]:
            return  # 证明不了后面还有没有
        if following:
            chain["cursors"].add(following)
            self._open[key] = chain | {"next": following}
        elif floor is None or floor * NS <= chain["at"]:
            value = (None if floor is None else floor * NS, tuple(chain["refs"]), frozenset(chain["tickers"]))
            self._listings.append(Fact((rec["environment"], "listing", series), (chain["at"], now, rec["ingest_seq"], rec["raw_ref"]), value, rec["raw_ref"], now, "V1", chain["at"]))

    def close(self) -> None:
        self._table = FactTable(self._listings)

    def members(self, environment: str, series: str, t: int) -> list[tuple[str, int, str, str | None]]:
        """（合约, 首次见到, 证据, 归属不可证的原因）。"""
        found = self._members.get((environment, series), {})
        return [(k, at, ref, None if proven is not None and proven <= t else doubt) for k, (at, ref, proven, doubt) in sorted(found.items()) if at <= t]

    def events(self, environment: str, series: str, t: int) -> list[CatalogEvent]:
        return [CatalogEvent(e, at, ref) for e, (at, ref) in sorted(self._events.get((environment, series), {}).items()) if at <= t]

    def listing(self, environment: str, series: str, t: int, max_age_ns: int | None):
        """(答复, 内容)。最近一次走完的目录；过期时内容照给。"""
        entity = (environment, "listing", series)
        a = self._table.as_of(entity, t, max_age_ns=max_age_ns)
        return a, self._table.as_of(entity, t, max_age_ns=None).value, self._tried.get((environment, series), t + 1) <= t
