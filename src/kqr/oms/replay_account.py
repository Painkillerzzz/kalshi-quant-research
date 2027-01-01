"""回放中的账户：风控、订单状态机与正式账本，接到调度器的账户接口上。

回放把请求与回报分开投递，所以这里不直接调用交易所，也不提供查单：那会让账户提前看到尚未送达的回报。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from kqr.catalog.types import FeeQuery
from kqr.ledger.book import Book
from kqr.ledger.types import CancelRequested, CashMove, Fill, OrderClosed
from kqr.oms.engine import LIVE, Oms, Timing
from kqr.oms.ledger_account import LedgerAccount
from kqr.oms.ports import Scopes, VenueFill, VenueOrder
from kqr.oms.risk import RiskConfig
from kqr.replay.api import Event, GateResult, Report, Submission


@dataclass(frozen=True)
class View:
    """交给策略的只读快照。"""

    available_e6: Mapping[int, int]
    positions: Mapping[str, int]
    live_orders: tuple[str, ...]


class _Undelivered:
    """回放起点处的空交易所，只用于首次对账；其后任何调用都是错误。"""

    def __init__(self, environment: str, cash_e6: dict[int, int]):
        self.environment, self._cash = environment, cash_e6

    def open_orders(self):
        return []

    def fills(self, since_ns):
        return []

    def positions(self):
        return {}

    def cash_e6(self):
        return self._cash


class ReplayAccount:
    """`pnl_e6` 缺省为保守估值：总现金减累计外部净流量，持仓按零计。自定义估值同样须扣除 `external_flow_e6`。

    `sources` 给出费率（fees）、分组（scopes）与自定义估值（valuation）的版本，写入运行清单。那只是调用方的声明；
    费率表自带内容摘要时另记为 `fees_sha256`，没有则为空。
    """

    def __init__(self, path: Path, *, environment: str, account: str, cash_e6: dict[int, int], fees: FeeQuery, fee_environment: str,
                 precision_e6: int, precision_verified: bool, sources: Mapping[str, str], scopes: Callable[[str], Scopes | None], risk: RiskConfig, start_ns: int,
                 allow_reduce: bool = False, pnl_e6: Callable[["ReplayAccount"], int | None] | None = None):
        if path.exists():
            raise ValueError("回放须从空库开始")
        needed = {"fees", "scopes"} | ({"valuation"} if pnl_e6 else set())
        if set(sources) != needed or not all(isinstance(v, str) and v for v in sources.values()):
            raise ValueError(f"须给出 {sorted(needed)} 的版本")
        self._now, self._environment, self._allow_reduce, self._cancels = start_ns, environment, allow_reduce, 0
        self._canceling: set[str] = set()  # 撤单已发出，且未被答复“没有此单”
        self._reported = 0  # 已写入运行记录的最后一条费率依据
        self.config = {
            "cash_e6": {str(k): v for k, v in sorted(cash_e6.items())}, "precision_e6": precision_e6, "precision_verified": precision_verified, "fee_environment": fee_environment,
            "fees_sha256": getattr(fees, "sha256", None),
            "allow_reduce": allow_reduce, "sources": dict(sorted(sources.items())), "valuation": "cash_less_external_flow" if pnl_e6 is None else "custom",
            "risk": {"digest": risk.digest, "limits": dict(sorted(risk.limits.items())), "allow_resting": risk.allow_resting,
                     "timezone": str(risk.timezone), "environments": sorted(risk.environments)},
        }
        value = pnl_e6 or (lambda me: sum(me.ledger.cash_totals().values()) - me.external_flow_e6)
        self.oms = Oms(
            path, environment=environment, account=account, venue=_Undelivered(environment, cash_e6),
            open_account=lambda db: LedgerAccount(db, environment, fees, fee_environment=fee_environment, precision_e6=precision_e6, precision_verified=precision_verified),
            scopes=scopes, risk=risk, pnl_e6=lambda: value(self), clock=lambda: self._now, timing=Timing(0, 0),
        )
        try:
            for shard, amount in sorted(cash_e6.items()):
                self.oms.record(CashMove(environment, f"initial:{shard}", "external_flow", shard, amount, "replay:config"))
            if diffs := self.oms.sync():
                raise ValueError(f"起始状态不一致: {diffs}")
            self.oms.tick()  # 记下起点的损益水位，首个决策前的亏损也算数
        except BaseException:
            self.oms.close()
            raise

    @property
    def ledger(self) -> Book:
        """供报告与审计只读使用。写入一律经 OMS。"""
        return self.oms.account.state

    @property
    def external_flow_e6(self) -> int:
        """累计外部净流入，取自账本科目，含初始入金。重复送达只计一次；调整（adjustment）属于损益，不在其内。"""
        return -self.ledger.balance("external_flow")

    def fee_evidence(self) -> list[dict]:
        """每次预留与每笔成交所用的费率公告，随运行结果一并留存。"""
        return self.oms.account.fee_evidence()

    def facts(self) -> list[tuple[object, int]]:
        """按入账次序的 (事实, 时刻)，供研究导出重放账本。"""
        return self.oms.account.facts()

    def _new_evidence(self) -> tuple[dict, ...]:
        """上次以来新增的费率依据。先前搁置的成交可能在之后的调用中才入账，所以按新增取，不按本次的对象取。"""
        self._reported, rows = self.oms.account.fee_evidence_after(self._reported)
        return tuple(rows)

    def close(self) -> None:
        self.oms.close()

    def view(self, now_ns: int) -> View:
        self._now = now_ns
        state = self.ledger
        return View(
            {s: state.shard(s).available_e6 for s in state.cash_totals()}, state.positions(),
            tuple(o.intent.intent_id for o in self.oms.orders() if o.state in LIVE),
        )

    def on_intents(self, intents: Sequence[object], now_ns: int) -> GateResult:
        self._now = now_ns
        out, refused = [], []
        for item in intents:
            if isinstance(item, CancelRequested):
                known = {o.intent.intent_id: o for o in self.oms.orders()}.get(item.intent_id)
                if known is None or known.state not in LIVE - {"CLOSING"}:
                    refused.append((item.intent_id, "order_not_live"))
                    continue
                self.oms.mark_cancel(item.intent_id, item.evidence_id)
                out.append(self._cancel(item))
                continue
            order, send = self.oms.prepare(item, self._allow_reduce)
            if send:
                out.append(Submission(item.intent_id, (self._environment, item.market.ticker), replace(item, count_e2=order.count_e2)))
            if not send or order.reason:
                refused.append((item.intent_id, order.reason or "duplicate_intent"))
        return GateResult(tuple(out), tuple(refused), self._new_evidence())

    def _cancel(self, request: CancelRequested) -> Submission:
        self._cancels += 1
        self._canceling.add(request.intent_id)
        return Submission(f"{request.intent_id}:cancel:{self._cancels}", (self._environment, self.oms.order(request.intent_id).intent.market.ticker), request)

    def on_clock(self, now_ns: int) -> GateResult:
        """调度器在每次送达之后、每个决策之前调用。检查亏损限额与告警，只返回停机撤单及须补发的撤单。"""
        self._now = now_ns
        due = [i for i in self.oms.watch() if i not in self._canceling]
        return GateResult(tuple(self._cancel(CancelRequested(self._environment, i, "oms:halt")) for i in due))

    def on_report(self, report: Report, now_ns: int) -> tuple[dict, ...]:
        self._now = now_ns
        body = report.body
        order = self.oms.order(body.intent_id)
        market = order.intent.market

        def seen(status: str, filled: int, remaining: int, reason: str | None = None) -> None:
            where = body.intent_id, body.intent_id, market.ticker, market.exchange_index
            self.oms.on_order(VenueOrder(*where, status, filled, remaining, report.report_id, reason))

        if report.kind == "cancel_rejected" and body.cause == "unknown_order":
            self._canceling.discard(body.intent_id)  # 撤单先于委托到达，委托受理后补发；“已了结”则等其终态送达
        if isinstance(body, OrderClosed):
            seen({"filled": "executed", "rejected": "rejected"}.get(body.reason, "canceled"), body.filled_count_e2, 0, body.reason)
        elif report.kind in ("accepted", "rested", "fill") and order.order_id is None:
            seen("resting", 0, order.count_e2)  # 首个回报证明已受理
        if isinstance(body, Fill):
            self.oms.on_fills([VenueFill(
                body.fill_id, body.intent_id, market.exchange_index, body.ticker, body.outcome_side, body.yes_price_e4, body.count_e2, body.role,
                body.exec_at_ns, body.exec_seq, body.evidence_id,
            )])
        return self._new_evidence()

    def on_account_event(self, event: Event, now_ns: int) -> tuple[dict, ...]:
        self._now = now_ns
        self.oms.record(event.payload)
        return self._new_evidence()
