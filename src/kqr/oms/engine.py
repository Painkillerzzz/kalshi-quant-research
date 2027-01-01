"""订单状态机。先预留、后落意图日志、再发送；结果未知时只查证，从不重发。

官方语义决定了两条保守规则：读取可能落后于写入，所以“查不到”不等于“没下成”；订单了结后其
client_order_id 可立即重用，所以同号重发也可能多出一张单。因此没有任何自动重发路径。
"""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from pathlib import Path

from kqr.ledger.types import Fill, Intent, Reserve, decode, encode
from kqr.oms.ports import LOCAL_ENVIRONMENTS, Account, AccountFailed, FeeInvalid, Scopes, Venue, VenueFill, VenueOrder, VenueRejected
from kqr.oms.risk import Exposure, RiskConfig, evaluate
from kqr.oms.store import Fenced, Store, dumps

# CLOSING：对方已终态，但声明的成交尚未全部收到，或账本记的与对方不一致，或对方先后说法不一
_LIVE = {
    "RESERVED": {"SENDING", "NOT_SENT"},
    "SENDING": {"UNKNOWN", "OPEN", "CANCEL_PENDING", "CLOSING", "FILLED", "CANCELED", "REJECTED"},
    "UNKNOWN": {"OPEN", "CANCEL_PENDING", "CLOSING", "FILLED", "CANCELED", "REJECTED", "NOT_PLACED"},
    "OPEN": {"PARTIAL", "CANCEL_PENDING", "CLOSING", "FILLED", "CANCELED"},
    "PARTIAL": {"CANCEL_PENDING", "CLOSING", "FILLED", "CANCELED"},
    "CANCEL_PENDING": {"CLOSING", "FILLED", "CANCELED"},
    "CLOSING": {"FILLED", "CANCELED", "REJECTED"},
}
_NEVER_PLACED = frozenset({"NOT_SENT", "REJECTED", "NOT_PLACED"})  # 若又在对方出现，转为 CANCEL_PENDING 并告警
TRANSITIONS = {**_LIVE, "FILLED": set(), "CANCELED": {"CLOSING"}, "REFUSED": set(), **{s: {"CANCEL_PENDING"} for s in _NEVER_PLACED}}
TRANSITIONS["REJECTED"] |= {"CLOSING"}  # 改判，见 correct_close
LIVE = frozenset(_LIVE)
RESTING = frozenset({"OPEN", "PARTIAL"})
ENDED = frozenset({"CLOSING", "FILLED", "CANCELED"})

AMBIGUOUS_CODES = frozenset({"order_in_progress", "order_already_exists"})
ALERT_KINDS = frozenset({
    "unknown_order", "unknown_order_overdue", "fills_missing", "cancel_unconfirmed", "duplicate_external_order", "order_resurfaced", "order_mismatch",
    "foreign_order", "fill_unmatched", "fill_invalid", "fill_conflict", "fill_not_booked", "fill_after_close", "ledger_rejected", "ledger_failed", "fee_invalid",
    "reconcile_mismatch", "daily_loss", "drawdown", "loss_unknown", "manual_halt",
})  # 看板等下游据此核对，不得只认其中一部分
SELF_CLOSING = frozenset({"unknown_order", "fills_missing", "cancel_unconfirmed"})  # 查证后自动解除，不接受人工解除


def _reason_fits(reason: str | None, tif: str, filled_e2: int, count_e2: int) -> bool:
    """终态原因与成交量、有效方式是否相容。"""
    match reason:
        case None:
            return True
        case "filled":
            return filled_e2 == count_e2
        case "ioc_remainder":
            return tif == "ioc" and filled_e2 < count_e2
        case "fok_unfilled":
            return tif == "fok" and filled_e2 == 0
        case "rejected":
            return filled_e2 == 0
        case "cancelled" | "expired":
            return filled_e2 < count_e2
    return False


class Conflict(ValueError):
    """同一意图标识带来了不同内容。"""


class Refused(RuntimeError):
    """人工操作的前提不满足。"""


@dataclass(frozen=True, slots=True)
class Timing:
    settle_ns: int  # 对方读接口追上写入所需的上限
    unknown_review_ns: int  # 未知订单超过此时长须人工介入


@dataclass(frozen=True, slots=True)
class Order:
    intent: Intent
    allow_reduce: bool
    state: str
    count_e2: int  # 批准数量，可能小于意图数量
    reason: str
    epoch: int
    order_id: str | None = None
    booked_e2: int = 0
    seen_e2: int = 0  # 对方报告过的最大累计成交
    declared_e2: int | None = None  # 对方声明的最终累计成交
    ledger_closed_e2: int | None = None  # 已向账本声明的累计成交
    closed_reason: str | None = None  # 对方给出的终态原因，未给出时为空，不推测
    closed_evidence_id: str | None = None  # 该终态的原始回报
    ledger_reason: str | None = None  # 账本当前采用的终态原因，与 closed_reason 不同即未对齐
    ledger_evidence_id: str | None = None
    claims: tuple[tuple[int, str | None, str], ...] = ()  # 对方给过的各种终态：(累计成交, 原因, 首份证据)，只增不减
    ruled: int = 0  # 其中已由人工裁决的份数
    cancel_requested: bool = False
    since_ns: int = 0  # 进入当前状态的时刻
    sent_at_ns: int | None = None
    absent_checks: int = 0
    absent_since_ns: int | None = None

    def reason_for(self, declared_e2: int) -> str:
        """账本应记的终态原因。对方没有给出时按成交量与有效方式取，因为账本的原因是必填项。"""
        guess = {"ioc": "ioc_remainder", "fok": "fok_unfilled", "gtc": "cancelled"}[self.intent.tif]
        return self.closed_reason or ("filled" if declared_e2 == self.count_e2 else guess)

    def aligned(self, declared_e2: int) -> bool:
        return (self.ledger_closed_e2, self.ledger_reason) == (declared_e2, self.reason_for(declared_e2))

    @property
    def unsettled(self) -> bool:
        """对方给过不止一种终态而尚未裁决，或账本与所采用的一份不符。只有人工 `correct_close` 能消除。"""
        return len(self.claims) > max(self.ruled, 1) or self.declared_e2 is not None and not self.aligned(self.declared_e2)

    def adopt(self, claim: tuple[int, str | None, str]) -> "Order":
        return replace(self, declared_e2=claim[0], closed_reason=claim[1], closed_evidence_id=claim[2])

    def hear(self, filled_e2: int, reason: str | None, evidence_id: str) -> "Order":
        """记下一份终态。说过的不变；同数量而先前缺原因的补上原因；其余作为新说法留存，采用的仍是最早一份。"""
        claim = filled_e2, reason, evidence_id
        for n, (filled, known, _) in enumerate(self.claims):
            if filled == filled_e2 and reason in (None, known):
                return self
            if filled == filled_e2 and known is None:
                adopted = (self.declared_e2, self.closed_reason) == (filled, None)
                order = replace(self, claims=(*self.claims[:n], claim, *self.claims[n + 1:]))
                return order.adopt(claim) if adopted else order
        order = replace(self, claims=(*self.claims, claim))
        return order if self.claims and self.declared_e2 is not None else order.adopt(claim)

    def body(self) -> dict:
        row = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("intent", "allow_reduce")}
        return {**row, "request": encode(Reserve(self.intent, (), self.allow_reduce, "oms"))}

    @classmethod
    def load(cls, body: dict) -> "Order":
        request = decode(body["request"])
        rest = {**body, "claims": tuple(tuple(c) for c in body["claims"])}
        return cls(intent=request.intent, allow_reduce=request.allow_reduce, **{k: v for k, v in rest.items() if k != "request"})


class Oms:
    def __init__(self, path: Path, *, environment: str, account: str, venue: Venue, open_account: Callable[..., Account],
                 scopes: Callable[[str], Scopes | None], risk: RiskConfig, pnl_e6: Callable[[], int | None],
                 clock: Callable[[], int], timing: Timing):
        """pnl_e6 给出扣除外部资金进出后的累计损益，持仓按可清算下界估值；无法估值时为 None。"""
        if environment not in LOCAL_ENVIRONMENTS:
            raise ValueError(f"不支持的环境 {environment}")
        if venue.environment != environment:
            raise ValueError(f"执行适配器属于 {venue.environment}，不是 {environment}")
        self.environment, self.account_id, self.venue, self._risk = environment, account, venue, risk
        self.scopes, self.pnl_e6, self.clock, self.timing = scopes, pnl_e6, clock, timing
        self.store = Store(path, {"environment": environment, "account": account}, clock)
        self._open_account = open_account
        self._ready = False
        self._identified = False  # 刚认出一张外部订单，先前无主的成交值得重试
        self._diff_since: dict[str, int] = {}
        try:
            with self.store.tx():
                self.store.event("configured", None, {"risk_digest": risk.digest, "timing": asdict(timing)})
                if self.store.meta("synced_at_ns") is None:  # 新库从此刻起认领成交，更早的历史不属于它
                    self.store.set_meta("synced_at_ns", str(max(0, clock() - timing.settle_ns)))
            self.account = open_account(self.store.db)  # 在事务外打开，账本自己建表并核对
            self._load()
        except BaseException:
            self.store.close()
            raise

    @property
    def risk(self) -> RiskConfig:
        """只读：换限额须重新启动，新摘要随之写入日志。"""
        return self._risk

    def close(self) -> None:
        self.store.close()

    def _load(self) -> None:
        self._orders = {i: Order.load(b) for i, b in self.store.orders().items()}
        self._by_external = {(o.intent.market.exchange_index, o.order_id): i for i, o in self._orders.items() if o.order_id}

    @contextmanager
    def _tx(self):
        failure = None
        try:
            with self.store.tx():
                try:
                    yield
                except AccountFailed as e:  # 提交作废的事实与告警；状态表与日志总是成对写入，提交不会破坏二者一致
                    failure = e
                    self._alert("ledger_failed", "oms:ledger")
            if failure:
                raise failure
        except Fenced:
            self._ready = False
            raise  # 已被取代，不再碰库
        except BaseException as e:
            self._ready = False  # 写入失败后，内外状态可能已不一致，须重新对账
            # 内存状态可能已超前于库，全部重读。账本作废的已经提交，内存与库一致，且重放未必能重现那次失败，所以沿用
            if self.store.db is not None and (failure is None or e is not failure):
                self.account = self._open_account(self.store.db)
                self._load()
            raise

    # ---- 查询 ----

    def order(self, intent_id: str) -> Order:
        return self._orders[intent_id]

    def orders(self) -> list[Order]:
        return list(self._orders.values())

    def alerts(self, only_open: bool = True) -> dict[int, dict]:
        return self.store.alerts(only_open)

    def _live(self) -> list[Order]:
        return [o for o in self._orders.values() if o.state in LIVE]

    # ---- 状态与告警，均须在事务内 ----

    def _save(self, order: Order, cause: str, **patch) -> Order:
        state = patch.get("state", order.state)
        if state != order.state:
            if state not in TRANSITIONS[order.state]:
                raise RuntimeError(f"非法转移 {order.state} → {state}")
            patch["since_ns"] = self.clock()
        order = replace(order, **patch)
        intent_id = order.intent.intent_id
        self.store.put_order(intent_id, order.body(), cause)
        self._orders[intent_id] = order
        if order.order_id:
            self._by_external[order.intent.market.exchange_index, order.order_id] = intent_id
        return order

    def _alert(self, kind: str, evidence_id: str, *, market: str | None = None, intent_id: str | None = None, detail: str = "") -> None:
        """同一对象的同类告警只开一条。任何未解除的告警都禁止新单。"""
        key = {"kind": kind, "market": market, "intent_id": intent_id, "detail": detail}
        if any(all(a[k] == v for k, v in key.items()) for a in self.alerts().values()):
            return
        self.store.open_alert({
            **key, "effect": "no_new_orders", "needs_review": kind not in SELF_CLOSING, "evidence_id": evidence_id,
            "opened_at_ns": self.clock(), "closed_at_ns": None, "recovery_evidence_id": None, "reviewer": None, "note": None,
        })

    def _resolve(self, kind: str, intent_id: str, evidence_id: str) -> None:
        for alert_id, a in self.alerts().items():
            if (a["kind"], a["intent_id"]) == (kind, intent_id):
                self.store.close_alert(alert_id, {**a, "closed_at_ns": self.clock(), "recovery_evidence_id": evidence_id})

    # ---- 下单 ----

    def submit(self, intent: Intent, allow_reduce: bool = False) -> Order:
        """同一意图重复提交返回原订单。返回后以订单状态为准，不抛出交易所错误。"""
        if intent.environment != self.environment:
            raise ValueError("意图环境不符")
        if known := self._orders.get(intent.intent_id):
            if known.intent != intent:
                raise Conflict(intent.intent_id)
            return known
        with self._tx():
            order = self._approve(intent, allow_reduce)
        if order.state == "RESERVED":
            self._send(order)
        return self.order(intent.intent_id)

    def prepare(self, intent: Intent, allow_reduce: bool = False) -> tuple[Order, bool]:
        """供请求与回报分开投递的回放使用：只做到“已落库、可发送”。第二项为真时，调用方须恰好发送一次。"""
        if intent.intent_id in self._orders:
            return self.submit(intent, allow_reduce), False
        if intent.environment != self.environment:
            raise ValueError("意图环境不符")
        with self._tx():
            order = self._approve(intent, allow_reduce)
        sent = order.state == "RESERVED" and self._begin(order)
        return self.order(intent.intent_id), sent

    def _blocks(self) -> tuple[str, ...]:
        kinds = sorted({f"alert:{a['kind']}" for a in self.alerts().values()})
        return (*(() if self._ready else ("not_synced",)), *kinds)

    def _approve(self, intent: Intent, allow_reduce: bool) -> Order:
        now = self.clock()
        used = decision = None
        reasons, count = self._blocks(), 0
        if not reasons:
            used = self._exposure(intent)
            decision = evaluate(self.risk, self.account_id, intent, allow_reduce, used, self.scopes(intent.market.ticker),
                                lambda n: self._quote(replace(intent, count_e2=n)), now)
            reasons, count = decision.reasons, decision.count_e2
        seq = self.store.event("risk_decision", intent.intent_id, {
            "outcome": decision.outcome if decision else "reject", "count_e2": count, "reasons": reasons,
            "used": used and asdict(used), "risk_digest": self.risk.digest, "strategy_id": intent.strategy_id,
        })
        if count:
            asked = count
            count, reason = self.account.reserve(replace(intent, count_e2=asked), allow_reduce and intent.tif != "fok", f"oms:event:{seq}", now)
            if count != asked:
                reasons = (*reasons, f"account:{reason}")
        order = Order(intent, allow_reduce, "RESERVED" if count else "REFUSED", count, ",".join(reasons), self.store.epoch, since_ns=now)
        return self._save(order, order.state.lower())

    def _quote(self, intent: Intent) -> int | None:
        try:
            return self.account.quote_e6(intent)
        except FeeInvalid as e:
            self._fee_invalid(intent, e)
            return None  # 本单按费率未知拒绝，告警使其后的新单也被拒

    def _fee_invalid(self, intent: Intent, error: FeeInvalid) -> None:
        self._alert("fee_invalid", f"oms:intent:{intent.intent_id}", market=intent.market.ticker)
        self.store.event("fee_invalid", intent.intent_id, {"error": str(error)})

    def _exposure(self, intent: Intent) -> Exposure:
        """持仓最坏损失加全部在途预留。持仓市场分组不明时按同组计，宁可高估。"""
        mine, market = self.scopes(intent.market.ticker), intent.market.ticker
        lines = [(t, c) for t, c in self.account.position_costs_e6().items()]
        live = self._live()
        inflight = [(o.intent.market.ticker, self.account.reserved_e6(o.intent.intent_id)) for o in live]

        def total(same: Callable[[Scopes, Scopes], bool]) -> int:
            return sum(c for t, c in lines + inflight if (s := self.scopes(t)) is None or mine is None or same(s, mine))

        loss, drawdown, _ = self._mark()
        return Exposure(
            market_e6=sum(c for t, c in lines + inflight if t == market),
            event_e6=total(lambda a, b: a.event == b.event),
            station_day_e6=total(lambda a, b: a.station_day == b.station_day is not None),
            underlying_e6=total(lambda a, b: a.underlying == b.underlying is not None),
            account_e6=sum(c for _, c in lines + inflight),
            inflight_e6=sum(c for _, c in inflight), inflight_orders=len(live), day_loss_e6=loss, drawdown_e6=drawdown,
        )

    def _mark(self) -> tuple[int | None, int | None, str]:
        """记录损益水位，返回（当日亏损, 回撤, 无法估值的原因）。新一天的起点取前一日最后水位与当前值的较高者，停机期间的亏损不会漏掉。"""
        problem = ""
        try:
            pnl = self.pnl_e6()
            if pnl is not None and type(pnl) is not int:
                raise TypeError("估值须为整数")
        except Exception as e:
            pnl, problem = None, type(e).__name__
        if pnl is None or self.risk.timezone is None:
            return None, None, problem
        day = datetime.fromtimestamp(self.clock() // 10**9, self.risk.timezone).date().isoformat()
        last, peak = self.store.meta("pnl_last"), self.store.meta("pnl_peak")
        if day > (self.store.meta("pnl_day") or ""):  # 只向前翻日，时钟回拨不重置起点
            self.store.set_meta("pnl_day", day)
            self.store.set_meta("pnl_day_base", str(pnl if last is None else max(pnl, int(last))))
        peak = pnl if peak is None else max(pnl, int(peak))
        self.store.set_meta("pnl_peak", str(peak))
        self.store.set_meta("pnl_last", str(pnl))
        return int(self.store.meta("pnl_day_base")) - pnl, peak - pnl, ""

    def _begin(self, order: Order) -> bool:
        """发送前的最后一步。返回真之后，外部可能已有订单。"""
        with self._tx():
            if order.intent.valid_until_ns <= self.clock():
                self._never_placed(order, "NOT_SENT", "intent_expired", "oms:not_sent")
                return False
            self._save(order, "sending", state="SENDING", sent_at_ns=self.clock())
        return True

    def _send(self, order: Order) -> None:
        intent = order.intent
        if not self._begin(order):
            return
        # 自此到收到明确答复之前，任何中断都意味着结果未知
        try:
            reply = self.venue.submit(intent.intent_id, intent, order.count_e2)
        except VenueRejected as e:
            with self._tx():
                if (order := self.order(intent.intent_id)).state != "SENDING":  # 发送期间已有回报证明它在场
                    self._alert("order_mismatch", e.evidence_id, market=intent.market.ticker, intent_id=intent.intent_id, detail=e.code)
                elif e.code in AMBIGUOUS_CODES:
                    self._unknown(order, e.code)
                else:
                    self._never_placed(order, "REJECTED", e.code, e.evidence_id)
            return
        except Exception as e:
            with self._tx():
                if (order := self.order(intent.intent_id)).state == "SENDING":
                    self._unknown(order, type(e).__name__)
            return
        with self._tx():
            self._observe(reply)
            if self.order(intent.intent_id).state == "SENDING":  # 答复自相矛盾，未被采信
                self._unknown(self.order(intent.intent_id), "reply_not_accepted")
        if self._identified:
            self._retry_fills()

    def _unknown(self, order: Order, reason: str) -> None:
        self._save(order, "unknown", state="UNKNOWN", reason=reason)
        self._alert("unknown_order", f"oms:intent:{order.intent.intent_id}", market=order.intent.market.ticker, intent_id=order.intent.intent_id)

    def _close_refused(self, order: Order, problem: str, evidence_id: str) -> None:
        """账本没有受理终态：告警，订单停在原状态并继续占用预留，下次查证时重试。"""
        self._alert("ledger_rejected", evidence_id, market=order.intent.market.ticker, intent_id=order.intent.intent_id, detail=problem)

    def _never_placed(self, order: Order, state: str, reason: str, evidence_id: str) -> None:
        intent_id = order.intent.intent_id
        if problem := self.account.close(intent_id, 0, "rejected", evidence_id, self.clock()):
            self._close_refused(order, problem, evidence_id)
            return
        claim = 0, "rejected", evidence_id
        why = {"closed_reason": "rejected", "closed_evidence_id": evidence_id, "claims": (claim,)} if state == "REJECTED" else {}
        self._save(order, state.lower(), state=state, reason=reason, declared_e2=0, ledger_closed_e2=0, ledger_reason="rejected", ledger_evidence_id=evidence_id, **why)
        self._resolve("unknown_order", intent_id, evidence_id)

    # ---- 对方回报 ----

    def on_order(self, report: VenueOrder) -> None:
        with self._tx():
            self._observe(report)
        if self._identified:
            self._retry_fills()

    def _observe(self, report: VenueOrder) -> None:
        """采信一份订单状态。对方读接口可能给出旧状态，所以终态不回退、累计成交不减少。"""
        order = self._orders.get(report.client_order_id)
        if order is None or order.state == "REFUSED":
            if report.status == "resting":
                self._alert("foreign_order", report.evidence_id, market=report.ticker, detail=report.order_id)
            return
        intent, market = order.intent, order.intent.market
        where = {"market": market.ticker, "intent_id": intent.intent_id}
        ended, rejected = order.state in ENDED, report.status == "rejected"
        final, refused = report.status in ("canceled", "executed") or rejected and ended, rejected and not ended
        reason = report.reason or ("rejected" if rejected else None)
        if order.order_id not in (None, report.order_id):
            self._alert("duplicate_external_order", report.evidence_id, **where, detail=report.order_id)
            return
        if (
            (report.ticker, report.exchange_index) != (market.ticker, market.exchange_index)
            or not 0 <= report.filled_e2 <= order.count_e2
            or report.status == "resting" and report.filled_e2 + report.remaining_e2 != order.count_e2
            or report.status == "executed" and report.filled_e2 != order.count_e2
            or final and (report.filled_e2 % market.count_step_e2 or intent.tif == "fok" and report.filled_e2 not in (0, order.count_e2))
            or final and (report.remaining_e2 or report.filled_e2 < order.booked_e2)
            or final and not _reason_fits(reason, intent.tif, report.filled_e2, order.count_e2)
            or (reason == "rejected") != rejected
            or refused and (report.filled_e2 or report.remaining_e2 or order.state not in ("SENDING", "UNKNOWN", "REJECTED", "NOT_PLACED"))
            or refused and order.order_id and order.state in ("SENDING", "UNKNOWN")
            or not (final or refused or report.status == "resting")
        ):
            self._alert("order_mismatch", report.evidence_id, **where, detail=report.order_id)
            return
        if refused:
            if order.state in ("SENDING", "UNKNOWN"):
                self._never_placed(order, "REJECTED", reason, report.evidence_id)
            return
        heard = order.hear(report.filled_e2, reason, report.evidence_id) if final else order
        if ended or final and order.ruled and heard == order:  # 已裁决过的旧回报不算重新出现
            if heard != order:
                self._finish(replace(heard, seen_e2=max(order.seen_e2, report.filled_e2)), heard.declared_e2, report.evidence_id)
            return
        found = order.order_id is None or order.state == "UNKNOWN"
        order = replace(order, order_id=report.order_id, seen_e2=max(order.seen_e2, report.filled_e2))
        if order.state in _NEVER_PLACED:
            self._alert("order_resurfaced", report.evidence_id, **where)
            order = self._save(order, "resurfaced", state="CANCEL_PENDING", cancel_requested=True, declared_e2=None, closed_reason=None,
                               closed_evidence_id=None, ruled=0, claims=order.claims if final else ())  # 已受理即证明先前的拒收有误
        if final:
            order = order.hear(report.filled_e2, reason, report.evidence_id)
            if not self._finish(order, report.filled_e2, report.evidence_id):
                return
        elif found and order.state in ("SENDING", "UNKNOWN"):
            self._save(order, "accepted", state="CANCEL_PENDING" if order.cancel_requested else "OPEN")
        elif order != self.order(intent.intent_id):
            self._save(order, "progress")
        if found:
            self._resolve("unknown_order", intent.intent_id, report.evidence_id)
            self._identified = True

    def _finish(self, order: Order, declared_e2: int, evidence_id: str) -> bool:
        """对方终态已确认。声明的成交未到齐时停在 CLOSING，差额继续占用预留。账本拒收终态时不推进，返回假。

        对方先后说法不一，或账本先前已按另一数量、另一原因关闭的（误判未下成、拒收后又出现），也停在 CLOSING，等人工 `correct_close`。
        """
        intent = order.intent
        if order.ledger_closed_e2 is None:
            reason = order.reason_for(declared_e2)
            if problem := self.account.close(intent.intent_id, declared_e2, reason, evidence_id, self.clock()):
                self._close_refused(order, problem, evidence_id)
                self._save(order, "close_refused", declared_e2=None, closed_reason=None, closed_evidence_id=None, claims=())  # 已入账的成交与外部订单号照记
                return False
            order = replace(order, ledger_closed_e2=declared_e2, ledger_reason=reason, ledger_evidence_id=evidence_id)
        self._resolve("cancel_unconfirmed", intent.intent_id, evidence_id)
        order = replace(order, declared_e2=declared_e2)
        done = order.booked_e2 >= declared_e2 and not order.unsettled
        if len(order.claims) > max(order.ruled, 1):
            self._alert("order_mismatch", evidence_id, market=intent.market.ticker, intent_id=intent.intent_id,
                        detail=f"close_claims:{len(order.claims)}")
        elif order.ledger_closed_e2 == declared_e2 and not order.aligned(declared_e2):
            self._alert("order_mismatch", evidence_id, market=intent.market.ticker, intent_id=intent.intent_id,
                        detail=f"close_reason:{order.ledger_reason}->{order.reason_for(declared_e2)}")
        if order.booked_e2 > declared_e2:
            self._alert("fill_after_close", evidence_id, market=intent.market.ticker, intent_id=intent.intent_id)
        ended = "REJECTED" if order.closed_reason == "rejected" else "FILLED" if declared_e2 == order.count_e2 else "CANCELED"
        state = ended if done else "CLOSING"
        if done:
            self._resolve("fills_missing", intent.intent_id, evidence_id)
        self._save(order, state.lower(), state=state)
        return True

    def on_fills(self, fills: list[VenueFill]) -> None:
        """成交无条件受理：停机、撤单在途、终态之后都一样。每笔独立提交，一笔出错不影响其余。"""
        for fill in fills:
            try:
                with self._tx():
                    self._book(fill)
            except Fenced:
                raise
            except Exception as e:  # 账本拒收或作废，成交本身不能丢
                with self._tx():
                    self._hold(fill, "held", "fill_not_booked", type(e).__name__)

    def _retry_fills(self) -> None:
        """重试未入账的成交。在事务外逐笔进行，坏的一笔不会拖累订单状态。"""
        self._identified = False
        self.on_fills([VenueFill(**body) for status in ("parked", "held") for body in self.store.fills(status)])

    def _hold(self, fill: VenueFill, status: str, kind: str | None, problem: str = "", intent_id: str | None = None) -> None:
        """未入账的成交原样保存。kind 为空表示仍在等待查证，不告警。"""
        known = self.store.fill(fill.exchange_index, fill.fill_id)
        if not known or known[0] != status:
            self.store.put_fill(fill.exchange_index, fill.fill_id, status, asdict(fill))
        if kind:
            detail = f"{fill.exchange_index}:{fill.fill_id}" + (f":{problem}" if problem else "")
            self._alert(kind, fill.evidence_id or "none", market=fill.ticker, intent_id=intent_id, detail=detail)

    def _book(self, fill: VenueFill) -> None:
        key, body = (fill.exchange_index, fill.fill_id), asdict(fill)
        if known := self.store.fill(*key):
            economics = ("order_id", "ticker", "outcome_side", "yes_price_e4", "count_e2", "role")
            same = all(known[1][k] == body[k] for k in economics)
            if known[0] == "booked" and same or known[0] == "dismissed" and same:
                return
            if not same and known[0] != "dismissed":  # 复核时作废错误的一份后，另一份可以重新送达
                self.store.event("fill:conflict", None, body)
                self._alert("fill_conflict", fill.evidence_id, market=fill.ticker, detail=f"{key[0]}:{key[1]}")
                return

        intent_id = self._by_external.get((fill.exchange_index, fill.order_id))
        if intent_id is None:
            pending = any(o.state in ("SENDING", "UNKNOWN") for o in self._live())  # 可能属于尚未查清的订单
            self._hold(fill, "parked", None if pending else "fill_unmatched")
            return
        order = self.order(intent_id)
        intent = order.intent
        try:
            entry = Fill(
                environment=self.environment, fill_id=fill.fill_id, intent_id=intent_id, ticker=fill.ticker, outcome_side=fill.outcome_side,
                yes_price_e4=fill.yes_price_e4, count_e2=fill.count_e2, role=fill.role, exec_at_ns=fill.exec_at_ns, exec_seq=fill.exec_seq,
                evidence_id=fill.evidence_id,
            )
        except ValueError:
            self._hold(fill, "held", "fill_invalid", "malformed", intent_id)
            return
        worse = fill.yes_price_e4 > intent.limit_yes_e4 if intent.outcome_side == "yes" else fill.yes_price_e4 < intent.limit_yes_e4
        if (
            (fill.ticker, fill.outcome_side) != (intent.market.ticker, intent.outcome_side) or worse
            or order.booked_e2 + fill.count_e2 > order.count_e2
        ):
            self._hold(fill, "held", "fill_invalid", "contradicts_order", intent_id)
            return
        try:
            problem = self.account.book(entry, intent.market, self.clock())
        except FeeInvalid as e:
            self._fee_invalid(intent, e)
            problem = "fee_invalid"
        if problem:
            self._hold(fill, "held", "fill_not_booked", problem, intent_id)
            return
        self.store.put_fill(*key, "booked", body)
        order = replace(order, booked_e2=order.booked_e2 + fill.count_e2)
        if order.state in ("FILLED", "CANCELED"):
            self._save(order, "late_fill")
            self._alert("fill_after_close", fill.evidence_id, market=intent.market.ticker, intent_id=intent_id)
        elif order.state == "CLOSING" or order.booked_e2 == order.count_e2:
            self._finish(order, order.count_e2 if order.declared_e2 is None else order.declared_e2, fill.evidence_id)
        else:
            self._save(order, "fill", state="PARTIAL" if order.state == "OPEN" else order.state)

    # ---- 撤单 ----

    def request_cancel(self, intent_id: str, evidence_id: str) -> Order:
        """只登记并发出请求，不释放预留。尚未查到外部订单号时，查到后再发。"""
        order = self.mark_cancel(intent_id, evidence_id)
        if order.state == "CANCEL_PENDING":
            self._send_cancel(order)
        return self.order(intent_id)

    def mark_cancel(self, intent_id: str, evidence_id: str) -> Order:
        """只登记撤单意愿，由调用方发送。"""
        order = self.order(intent_id)
        if order.state in ("SENDING", "UNKNOWN", *RESTING) and not order.cancel_requested:
            with self._tx():
                try:
                    self.account.cancel_requested(intent_id, evidence_id, self.clock())
                except AccountFailed:  # 账本只为留痕，作废也不能妨碍撤单
                    self._alert("ledger_failed", "oms:ledger")
                state = "CANCEL_PENDING" if order.state in RESTING else order.state
                order = self._save(order, "cancel_requested", state=state, cancel_requested=True)
        return order

    def _send_cancel(self, order: Order) -> None:
        """对同一外部订单号重复撤单无害。拒绝或超时都不改变状态，留待下次查证：404 不代表订单已消失。"""
        market = order.intent.market
        with self._tx():  # 先核对所有权再发，被取代的实例不得继续操作
            self.store.event("cancel_sent", order.intent.intent_id, {"order_id": order.order_id})
        try:
            ack = self.venue.cancel(order.order_id, market.ticker, market.exchange_index)
        except Exception as e:
            with self._tx():
                self.store.event("cancel_unconfirmed", order.intent.intent_id, {"error": getattr(e, "code", type(e).__name__)})
                if self.order(order.intent.intent_id).state == "CANCEL_PENDING":  # 撤不掉就停止下新单，直到查明终态并重新对账
                    self._alert("cancel_unconfirmed", f"oms:intent:{order.intent.intent_id}", market=market.ticker, intent_id=order.intent.intent_id)
                    self._ready = False
            return
        with self._tx():
            self._observe(VenueOrder(ack.order_id, order.intent.intent_id, market.ticker, market.exchange_index, "canceled",
                                     order.count_e2 - ack.reduced_by_e2, 0, ack.evidence_id, "cancelled" if ack.reduced_by_e2 else None))

    # ---- 账户事实 ----

    def record(self, fact) -> str | None:
        """资金进出、结果公布与到账。与订单无关，但须经同一把锁写入同一账本。账本拒收时告警并返回原因。"""
        with self._tx():
            problem = self.account.record(fact, self.clock())
            if problem:
                self._alert("ledger_rejected", fact.evidence_id, market=getattr(fact, "ticker", None), detail=f"{type(fact).__name__}:{problem}")
        return problem

    # ---- 查证与周期任务 ----

    def _lookup(self, order: Order) -> str:
        """按 client_order_id 查证，返回 found / absent / ambiguous（多于一张）/ unavailable。"""
        intent = order.intent
        try:
            found = self.venue.find_orders(intent.intent_id, intent.market.ticker, intent.market.exchange_index)
        except Exception:
            return "unavailable"
        with self._tx():
            order = self.order(intent.intent_id)
            ours = next((o for o in found if o.order_id == order.order_id), found[0] if found else None)
            if ours:
                self._observe(ours)
            elif order.state == "UNKNOWN":
                self._save(order, "absent", absent_checks=order.absent_checks + 1, absent_since_ns=order.absent_since_ns or self.clock())
            extras = {o.order_id: o for o in found if o.order_id != (ours and ours.order_id)}
            for extra in extras.values():
                self._alert("duplicate_external_order", extra.evidence_id, market=intent.market.ticker, intent_id=intent.intent_id, detail=extra.order_id)
        if self._identified:
            self._retry_fills()
        for extra in extras.values():  # 只应有一张，多出来的一律撤掉
            if extra.status == "resting":
                try:
                    self.venue.cancel(extra.order_id, intent.market.ticker, intent.market.exchange_index)
                except Exception:
                    pass  # 下次查证时再撤，告警仍在
        return "ambiguous" if extras else "found" if ours else "absent"

    def _isolated(self, actions: list[Callable[[], object]]) -> list[Exception]:
        """逐张处理，一张出错不妨碍其余；错误由调用方最后抛出。"""
        errors = []
        for action in actions:
            try:
                action()
            except Fenced:
                raise
            except Exception as e:
                errors.append(e)
        return errors

    def _check_losses(self) -> None:
        """达到亏损限额即告警。设了亏损限额却算不出亏损，等于限额失效，同样告警，估值恢复也不自动解除。"""
        loss, drawdown, problem = self._mark()
        if loss is None and self.risk.limits.keys() & {"daily_loss_e6", "drawdown_e6"}:
            self._alert("loss_unknown", "oms:pnl", detail=problem)
        for kind, name, value in (("daily_loss", "daily_loss_e6", loss), ("drawdown", "drawdown_e6", drawdown)):
            if value is not None and name in self.risk.limits and value >= self.risk.limits[name] and value > 0:
                self._alert(kind, "oms:pnl")

    def _halted(self) -> bool:
        return any(a["needs_review"] for a in self.alerts().values())

    def watch(self) -> list[str]:
        """供回放使用，相当于不访问交易所的 `tick`：检查亏损限额，停机时登记撤掉全部挂单。返回待撤订单，由调用方发送，可重复调用。"""
        with self._tx():
            self._check_losses()
        if self._halted():
            for order in self._live():
                if order.state in RESTING:
                    self.mark_cancel(order.intent.intent_id, "oms:halt")
        return [o.intent.intent_id for o in self._live() if o.state == "CANCEL_PENDING"]

    def tick(self) -> list[str]:
        """周期调用：查证未知订单、补发撤单、检查亏损限额。有须复核的告警时撤掉全部挂单。返回仍可能在场的订单。"""
        now = self.clock()
        with self._tx():
            self._check_losses()
            for order in self._live():
                if order.state == "RESERVED":  # 发送前的事务失败，从未发出
                    self._never_placed(order, "NOT_SENT", "not_sent", "oms:not_sent")
                if order.state == "SENDING" and now - order.since_ns >= self.timing.settle_ns:
                    self._unknown(order, "no_reply")
        doubled = {a["intent_id"] for a in self.alerts().values() if a["kind"] == "duplicate_external_order"}
        errors = self._isolated([
            lambda o=o: self._lookup(o) for o in self.orders() if o.state in ("UNKNOWN", "CANCEL_PENDING") or o.intent.intent_id in doubled
        ])
        with self._tx():
            for order in self._live():
                where = {"market": order.intent.market.ticker, "intent_id": order.intent.intent_id}
                evidence = f"oms:intent:{order.intent.intent_id}"
                if order.state == "UNKNOWN" and now - order.since_ns >= self.timing.unknown_review_ns:
                    self._alert("unknown_order_overdue", evidence, **where)
                if order.state == "CLOSING" and order.booked_e2 < order.declared_e2 and now - order.since_ns >= self.timing.settle_ns:
                    self._alert("fills_missing", evidence, **where)
        halted = self._halted()
        cancels = [
            o.intent.intent_id for o in self._live()
            if o.state == "CANCEL_PENDING" or o.state in RESTING and o.intent.valid_until_ns <= now or halted and o.state in ("UNKNOWN", *RESTING)
        ]
        errors += self._isolated([lambda i=i: self.request_cancel(i, "oms:tick") for i in cancels])
        if errors:
            raise errors[0]
        return [o.intent.intent_id for o in self._live() if o.state != "CLOSING"]

    def sync(self) -> list[str]:
        """与对方全面对账，返回未解释的差异；为空才允许新单。启动后必须先成功一次。"""
        self._ready = False
        now = self.clock()
        with self._tx():
            for order in self._live():
                if order.state == "RESERVED":  # 发送前必先落 SENDING，所以可以断定从未发出
                    self._never_placed(order, "NOT_SENT", "not_sent", "oms:not_sent")
                elif order.state == "SENDING" and order.epoch != self.store.epoch:
                    self._unknown(order, "restart")
        failed = []

        def guarded(action, *args):  # 账本作废不妨碍查完其余订单，最后一并报告
            try:
                return action(*args)
            except AccountFailed as e:
                failed.append(e)
                return "unavailable"

        checked = {o.intent.intent_id: guarded(self._lookup, o) for o in self._live() if o.state not in ("SENDING", "CLOSING")}
        try:
            resting = self.venue.open_orders()
            positions, cash = self.venue.positions(), self.venue.cash_e6()
            fills = self.venue.fills(int(self.store.meta("synced_at_ns")))
        except Exception:
            return ["venue_unavailable"]
        for report in resting:
            guarded(self.on_order, report)
        self.on_fills(fills)
        if self.store.fills("parked"):  # 可能属于曾认定没下成的订单
            for order in self.orders():
                if order.state in _NEVER_PLACED and order.sent_at_ns is not None:
                    guarded(self._lookup, order)
        self._retry_fills()

        diffs = [f"foreign_order:{o.order_id}" for o in resting if self._by_external.get((o.exchange_index, o.order_id)) is None]
        diffs += [f"{r}:{i}" for i, r in checked.items() if r != "found" and self.order(i).state in LIVE - {"UNKNOWN"}]
        for o in self._live():
            if o.state in ("SENDING", "UNKNOWN", "CLOSING"):
                diffs.append(f"{o.state.lower()}:{o.intent.intent_id}")
            elif o.seen_e2 > o.booked_e2:
                diffs.append(f"fills_behind:{o.intent.intent_id}")
        diffs += [f"fill_{status}:{f['fill_id']}" for status in ("parked", "held") for f in self.store.fills(status)]
        try:
            mine = self.account.positions(), self.account.cash_e6()
        except AccountFailed as e:
            failed.append(e)
            mine = positions, cash
        if failed:
            diffs.append("ledger_failed")
        for name, ours, theirs in (("position", mine[0], positions), ("cash", mine[1], cash)):
            diffs += [f"{name}:{k}" for k in sorted(ours.keys() | theirs.keys()) if ours.get(k, 0) != theirs.get(k, 0)]
        self._diff_since = {d: self._diff_since.get(d, now) for d in diffs}
        with self._tx():
            self.store.event("sync", None, {"diffs": diffs})
            if not diffs:
                self.store.set_meta("synced_at_ns", str(max(0, now - self.timing.settle_ns)))
            # 未知与未到齐的订单另有告警，这里只管解释不了的
            stuck = [d for d, at in self._diff_since.items() if now - at >= self.timing.settle_ns and not d.startswith(("unknown:", "closing:", "sending:"))]
            if stuck:
                self._alert("reconcile_mismatch", "oms:sync")
        self._ready = not diffs
        return diffs

    # ---- 人工操作 ----

    def halt(self, note: str, evidence_id: str) -> None:
        """立即禁新单，下一次 tick 撤掉全部挂单。停机不等于平仓，持仓与未确认的撤单仍计入风险。"""
        with self._tx():
            self._alert("manual_halt", evidence_id, detail=note)

    @staticmethod
    def _require_reviewer(*texts: str) -> None:
        if not all(t.strip() for t in texts):
            raise Refused("须写明复核人、说明与证据")

    def clear(self, alert_id: int, reviewer: str, note: str, evidence_id: str) -> None:
        """人工复核后解除一条告警。之后仍须重新对账成功才能下单。"""
        self._require_reviewer(reviewer, note, evidence_id)
        alert = self.alerts().get(alert_id)
        if alert is None or not alert["needs_review"]:
            raise Refused("告警不存在、已解除，或只能由查证解除")
        if alert["kind"] == "ledger_failed":
            raise Refused("账本已作废，本库不能恢复交易，须查明原因后另建")
        order = self._orders.get(alert["intent_id"])
        apart = order is not None and order.state == "CLOSING" and order.unsettled
        if alert["kind"] in ("order_resurfaced", "duplicate_external_order") and order.state in LIVE or alert["kind"] == "order_mismatch" and apart:
            raise Refused("订单仍可能在场或终态未对齐，须先了结")
        with self._tx():
            self.store.close_alert(alert_id, {
                **alert, "closed_at_ns": self.clock(), "recovery_evidence_id": evidence_id, "reviewer": reviewer, "note": note,
            })
            if alert["kind"] == "drawdown" and (last := self.store.meta("pnl_last")) is not None:
                self.store.set_meta("pnl_peak", last)  # 复核人接受了这次回撤，从当前水位重新计
        self._ready = False

    def dismiss_fill(self, exchange_index: int, fill_id: str, reviewer: str, note: str, evidence_id: str) -> None:
        """人工作废一条未入账的成交记录：不属于本库，或内容有误而正确的一份将重新送达。持仓与现金差异不会因此消失。"""
        self._require_reviewer(reviewer, note, evidence_id)
        known = self.store.fill(exchange_index, fill_id)
        if not known or known[0] not in ("parked", "held"):
            raise Refused("没有这条未入账的成交")
        with self._tx():
            self.store.event("review", None, {"fill_id": fill_id, "reviewer": reviewer, "note": note, "evidence_id": evidence_id})
            self.store.put_fill(exchange_index, fill_id, "dismissed", known[1])
        self._ready = False

    def correct_close(self, intent_id: str, reviewer: str, note: str, evidence_id: str, *, filled_e2: int | None = None, reason: str | None = None) -> Order:
        """人工确认后，按对方给过的一份终态了结，并补记先前被拒收的成交。账本自身的异常另行复核。

        对方只有一种说法时可不指明；有多种时须用 `filled_e2`（必要时加 `reason`）选定一份，不替人取舍。
        裁决过的订单只在有成交被拒收时才可改判，且须选另一份。更正与补记在同一事务：该订单还有成交入不了账，
        就说明选得不对或那笔成交本身有误，整个更正撤回；有误的成交须先用 `dismiss_fill` 作废。
        账本的更正事实没有原因字段，所以更正前后的原因与证据写进备注；原终态记录不改写。
        """
        self._require_reviewer(reviewer, note, evidence_id)
        order = self.order(intent_id)
        source = order.intent.market.exchange_index, order.order_id

        def waiting() -> list[VenueFill]:
            return [VenueFill(**f) for f in self.store.fills("held") if (f["exchange_index"], f["order_id"]) == source]

        disputed = order.state == "CLOSING" and order.unsettled
        if not disputed and (order.state not in ("CLOSING", "CANCELED", "REJECTED") or not waiting()):
            raise Refused("账本终态与对方声明一致，或对方尚未声明终态")
        found = [c for c in order.claims if filled_e2 in (None, c[0]) and reason in (None, c[1])]
        if len(found) != 1:
            raise Refused(f"须选定对方给过的一份终态: {order.claims}")
        if not disputed and found[0][:2] == (order.declared_e2, order.closed_reason):
            raise Refused("改判须选另一份终态")
        if found[0][0] < order.booked_e2:
            raise Refused(f"已入账 {order.booked_e2}，不能按 {found[0][0]} 了结")
        order = replace(order.adopt(found[0]), ruled=len(order.claims))
        reason = order.reason_for(order.declared_e2)
        change = {
            "claims": order.claims,
            "from": {"filled_e2": order.ledger_closed_e2, "reason": order.ledger_reason, "evidence_id": order.ledger_evidence_id},
            "to": {"filled_e2": order.declared_e2, "reason": reason, "evidence_id": order.closed_evidence_id},
        }
        with self._tx():
            seq = self.store.event("review", intent_id, {"reviewer": reviewer, "note": note, "evidence_id": evidence_id, "correction": change})
            problem = None
            if not order.aligned(order.declared_e2):  # 选定的就是账本已有的一份时，只留上面的复核事件
                text = f"{reviewer}: {note} {dumps(change)}"
                problem = self.account.correct_close(intent_id, seq, order.declared_e2, text, evidence_id, self.clock())
                order = replace(order, ledger_closed_e2=order.declared_e2, ledger_reason=reason, ledger_evidence_id=evidence_id)
            if problem:
                self._alert("ledger_rejected", evidence_id, market=order.intent.market.ticker, intent_id=intent_id, detail=problem)
            else:
                self._finish(order, order.declared_e2, evidence_id)
                for fill in waiting():
                    self._book(fill)
                if left := waiting():
                    raise Refused(f"按 {order.declared_e2} 了结后仍有成交未能入账: {[f.fill_id for f in left]}")
        if problem:
            raise Refused(f"账本未受理更正: {problem}")
        self._ready = False
        return self.order(intent_id)

    def resolve_absent(self, intent_id: str, reviewer: str, note: str, evidence_id: str) -> Order:
        """人工认定未知订单确未下成并释放预留。查询只能证明“没查到”，所以这一步不自动做。"""
        self._require_reviewer(reviewer, note, evidence_id)
        order = self.order(intent_id)
        if order.state != "UNKNOWN":
            raise Refused(f"订单状态为 {order.state}")
        if (result := self._lookup(order)) != "absent":
            raise Refused(f"查证结果为 {result}")
        order = self.order(intent_id)
        if order.absent_checks < 2 or self.clock() - order.sent_at_ns < self.timing.settle_ns:
            raise Refused("查证次数或等待时间不足")
        try:
            fills = self.venue.fills(max(0, order.sent_at_ns - self.timing.settle_ns))
        except Exception:
            raise Refused("取不到成交记录") from None
        self.on_fills(fills)
        if any(f["ticker"] == order.intent.market.ticker for f in self.store.fills("parked")):
            raise Refused("该市场仍有无主成交")
        with self._tx():
            self.store.event("review", intent_id, {"reviewer": reviewer, "note": note, "evidence_id": evidence_id})
            self._never_placed(order, "NOT_PLACED", "reviewed_absent", evidence_id)
        if self.order(intent_id).state == "UNKNOWN":
            raise Refused("账本未受理，预留未释放")
        return self.order(intent_id)
