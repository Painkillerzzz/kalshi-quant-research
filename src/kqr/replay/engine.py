"""回放调度器。时间只由事件推进，不读系统时钟；相同清单得到逐字节相同的记录。

同一时刻的处理次序：已确定发生的行情 → 挂单到期与收盘 → 请求到达 → 回报与结算送达 → 决策。
"""

import heapq
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import kqr
from kqr.core.canonical import digest, sha256
from kqr.core.visibility import Answer
from kqr.ledger.types import CancelRequested
from kqr.replay.api import (
    ENVIRONMENTS,
    Account,
    AsOf,
    Clock,
    Decision,
    Event,
    GateResult,
    Kind,
    LatencyModel,
    Report,
    Strategy,
    Submission,
    TiePolicy,
    Venue,
    frozen,
)  # fmt: skip
from kqr.replay.record import Tally, lines, lines_sha256, plain
from kqr.replay.timeline import ExchangeLine, Feed, account_line, by_stream

MARKET, TIMER, ARRIVAL, DELIVERY, DECISION = range(5)
SCHEMA = "replay-manifest/2"
STRATEGY_ERROR = "strategy_error:"  # 只由调度器写入，收样检查据此判断策略是否出过错
SHA256 = re.compile("[0-9a-f]{64}")


def stream_order(streams: Iterable[str], tie_policy: str) -> list[str]:
    """不同来源同刻时的约定次序。两种规则相反，都没有真实依据。"""
    return sorted(streams, reverse=tie_policy == TiePolicy.ADVERSE_LAST)


def _row_problem(row) -> str | None:
    """bool 与 1 相等，摘要却不同，所以逐项认类型。零条的来源不列入清单。"""
    if not isinstance(row, Mapping) or set(row) != {"count", "kinds", "sha256"}:
        return "字段不符"
    counts = row["kinds"]
    if not isinstance(counts, Mapping) or not counts or not all(k in list(Kind) and type(n) is int and n > 0 for k, n in counts.items()):
        return "事件种类或条数不合法"
    if type(row["count"]) is not int or row["count"] != sum(counts.values()):
        return "条数与分项之和不符"
    if not isinstance(row["sha256"], str) or not SHA256.fullmatch(row["sha256"]):
        return "摘要格式不对"
    return None


def manifest_problem(manifest: Mapping) -> str | None:
    """清单中来源一节的格式是否正确、是否自相一致，没有问题则为空。只看清单本身，不能证明事件的内容。"""
    if not isinstance(manifest, Mapping) or manifest.get("schema") != SCHEMA:
        return f"清单格式不是 {SCHEMA}"
    streams, policy = manifest.get("streams"), manifest.get("tie_policy")
    if not isinstance(streams, Mapping) or not all(isinstance(name, str) and name for name in streams):
        return "清单没有合法的来源表"
    for name, row in streams.items():
        if problem := _row_problem(row):
            return f"清单中来源 {name} 的{problem}"
    if digest(streams) != manifest.get("events_sha256"):
        return "清单中各来源的摘要与汇总不符"
    if type(manifest.get("event_count")) is not int or manifest["event_count"] != sum(t["count"] for t in streams.values()):
        return "清单中的事件条数与分项之和不符"
    if policy not in list(TiePolicy) or manifest.get("stream_order") != stream_order(streams, policy):
        return "清单中的来源次序与同刻规则不符"
    return None


def source_sha256() -> str:
    """本次运行所用源码的摘要。提交号不能反映未提交的改动。"""
    root = Path(kqr.__file__).parent
    return digest({str(p.relative_to(root)): sha256(p.read_bytes()) for p in sorted(root.rglob("*.py"))})


class TooManyGuardCancels(RuntimeError):
    """账户对同一委托自行撤单的次数超过限额。撤单被拒的回报又引出下一次撤单，不设限则永远跑不完。"""


@dataclass(frozen=True)
class ReplayConfig:
    environment: str
    start_ns: int  # 决策时刻为 start、start+step……，不含 end。此前的事件用于预热，此后的照常处理完
    end_ns: int
    step_ns: int
    latency: LatencyModel
    tie_policy: TiePolicy
    seed: int
    params: Mapping
    inputs: Mapping[str, str]  # 每个可见数据源的输入摘要，键与 sources 相同
    code_version: str
    max_undecided: int = 10_000  # 每个来源同时留在内存里的事件上限；超过即终止运行，不截断
    max_guard_cancels: int = 10  # 账户对同一委托自行撤单（含补撤）的次数上限；超过即终止运行，不截断

    def __post_init__(self):
        if self.environment not in ENVIRONMENTS:
            raise ValueError("环境缺失或未知")
        if bad := [n for n in ("start_ns", "end_ns", "step_ns", "seed", "max_undecided", "max_guard_cancels") if type(getattr(self, n)) is not int]:
            raise TypeError(f"须为整数: {bad}")
        if self.max_undecided <= 0 or self.max_guard_cancels <= 0:
            raise ValueError("缓存与撤单限额须为正")
        if self.step_ns <= 0 or self.end_ns <= self.start_ns or not self.code_version:
            raise ValueError("决策时段或代码版本不合法")
        object.__setattr__(self, "tie_policy", TiePolicy(self.tie_policy))
        object.__setattr__(self, "params", frozen(self.params))
        object.__setattr__(self, "inputs", frozen(self.inputs))

    def decision_times(self) -> range:
        return range(self.start_ns, self.end_ns, self.step_ns)


@dataclass(frozen=True)
class ReplayResult:
    manifest: dict
    manifest_sha256: str
    trace: tuple[dict, ...]
    trace_sha256: str
    outcome_sha256: str  # 只含意图、风控结果、账户自行撤单与回报，用于比较两种同刻规则的结论
    stats: dict = field(default_factory=dict)

    def write(self, directory: Path) -> None:
        """写入新目录；已存在则拒绝，不覆盖旧运行。"""
        directory.mkdir(parents=True)
        summary = {"manifest_sha256": self.manifest_sha256, "trace_sha256": self.trace_sha256, "outcome_sha256": self.outcome_sha256, "stats": self.stats}
        (directory / "manifest.json").write_text(lines([self.manifest]), encoding="utf-8")
        with (directory / "trace.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(lines([t]) for t in self.trace)
        (directory / "result.json").write_text(lines([summary]), encoding="utf-8")


def _visible_state(sources: Mapping[str, AsOf], environment: str, now_ns: int, stress_ns: int):
    """绑定当前时刻的查询。用闭包而不是属性保存数据源，策略对象上没有可取用的句柄。"""
    known_ns = now_ns - stress_ns

    class State:
        __slots__ = ()

        def as_of(self, entity, *, max_age_ns, min_tier="V2"):
            if entity[0] != environment:
                raise ValueError("不得查询其他环境")
            if max_age_ns is not None and type(max_age_ns) is not int:
                raise TypeError("龄期上限须为整数")  # 下面的减法会把布尔变成整数，绕过数据源自己的核验
            if max_age_ns is not None and max_age_ns < stress_ns:
                return Answer(reason="stale")  # 任何内容都至少已有这么老
            return sources[entity[1]].as_of(entity, known_ns, max_age_ns=None if max_age_ns is None else max_age_ns - stress_ns, min_tier=min_tier)

        def trades(self, market, *, since_ns=None):
            return sources["book"].trades_as_of(market, known_ns, since_ns=since_ns)

        def trade_coverage(self, market):
            return sources["book"].trade_coverage_as_of(market, known_ns)

    return State()


def _quote(book, evidence_id, at_ns, reason=None, related=()) -> dict:
    side = lambda levels: levels[0][0] if levels else None  # noqa: E731
    return {"yes_bid_e4": side(book.bids) if book else None, "yes_ask_e4": side(book.asks) if book else None,
            "evidence_id": evidence_id, "at_ns": at_ns, "reason": reason, "related_evidence": list(related)}  # fmt: skip


class _Run:
    def __init__(self, config, events, feeds, sources, strategy, venue, account):
        self.c, self.sources, self.strategy, self.venue, self.account = config, sources, strategy, venue, account
        self.stats: Counter = Counter()
        self.trace: list[dict] = []
        self.heap: list[tuple] = []
        self.order = self.sent = 0
        self.last_book: dict = {}
        self.ordered: dict[str, tuple] = {}  # 已送出的委托 → （市场，账户环境）
        self.guarded: Counter = Counter()  # 账户对各委托自行撤单的次数
        self.timers: list[int] = []  # 已排定的唤醒时刻，由晚到早；只有早于全部已排定的才新增
        reverse = config.tie_policy is TiePolicy.ADVERSE_LAST
        streams = by_stream(events)
        self.digests = {name: Tally(rows) for name, rows in streams.items()}
        self.line = ExchangeLine(streams, feeds, self.digests, reverse, self.stats, config.max_undecided)
        self.wait()
        for at, e in account_line(streams, config.latency.feed_stress_ns, reverse, self.stats):
            self.push(at, DELIVERY, e)
        for i, at in enumerate(config.decision_times()):
            self.push(at, DECISION, i)

    def push(self, at_ns: int, phase: int, item) -> None:
        self.order += 1
        heapq.heappush(self.heap, (at_ns, phase, self.order, item))

    def log(self, at_ns: int, type_: str, **body) -> None:
        self.trace.append({"seq": len(self.trace), "at_ns": at_ns, "type": type_, **body})

    def seeded(self, *parts) -> int:
        return int(digest([self.c.seed, *parts])[:16], 16)

    def jitter(self, *parts) -> int:
        return self.seeded("jitter", *parts) % (self.c.latency.jitter_ns + 1)

    def go(self) -> None:
        handlers = {MARKET: self.market, TIMER: self.timer, ARRIVAL: self.arrival, DELIVERY: self.delivery, DECISION: self.decision}
        while self.heap:
            at, phase, _, item = heapq.heappop(self.heap)
            handlers[phase](at, item)
        self.stats["peak_buffered"] = self.line.peak

    # 交易所线

    def wait(self) -> None:
        """只排定最近的一次生效，其余留在来源里。"""
        if (at := self.line.next_ns()) is not None:
            self.push(at, MARKET, None)

    def market(self, at_ns, _) -> None:
        for p in self.line.settle(at_ns):
            self.apply(at_ns, p)
        self.wait()

    def apply(self, at_ns, placed) -> None:
        placed.applied, e = True, placed.event
        if e.kind in (Kind.BOOK, Kind.BOOK_INVALID):
            self.last_book[e.entity] = _quote(e.payload if e.kind is Kind.BOOK else None, e.evidence_id, at_ns, None if e.kind is Kind.BOOK else "invalid_book")
        self.reports(self.venue.on_event(e, at_ns), at_ns)

    def arrival(self, at_ns, item) -> None:
        submission, decision_quote = item
        tied = self.line.undecided(submission.entity, at_ns)
        position = 0
        if tied:
            scores = list(self.venue.preview(submission, tuple(p.event for p in tied), at_ns))
            if len(scores) != len(tied) + 1:
                raise ValueError("撮合试算的位置数不符")
            pick = min if self.c.tie_policy is TiePolicy.ADVERSE_FIRST else max
            position = scores.index(pick(scores))
            self.stats["tied_arrivals"] += 1
            self.stats["tie_sensitive_arrivals"] += min(scores) != max(scores)
        for p in tied[:position]:
            self.apply(at_ns, p)
        self.log(
            at_ns, "arrival", request_id=submission.request_id, entity=list(submission.entity), decision_quote=decision_quote,
            arrival_quote=self.last_book.get(submission.entity),
            tie={"candidates": len(tied), "position": position, "evidence_ids": [p.event.evidence_id for p in tied]},
        )  # fmt: skip
        self.reports(self.venue.on_submission(submission, at_ns), at_ns)

    def reports(self, reports, at_ns) -> None:
        for r in reports:
            if r.occurred_at_ns != at_ns:
                raise ValueError(f"回报 {r.report_id} 的时刻与交易所线不符")
            self.sent += 1  # 只数已发生的回报，抖动因此与未来的输入无关
            self.push(at_ns + self.c.latency.report_ns + self.jitter("report", r.report_id, self.sent), DELIVERY, r)
        self.arm(at_ns)

    def arm(self, at_ns) -> None:
        due = self.venue.next_deadline_ns()
        if due is not None and (not self.timers or max(due, at_ns) < self.timers[-1]):
            self.timers.append(max(due, at_ns))
            self.push(self.timers[-1], TIMER, None)

    def timer(self, at_ns, _) -> None:
        """没有新行情或新请求时，挂单也须按时终结，否则预留一直不释放。原挂单已撤或已改期的，只重新排定。"""
        self.timers.pop()
        due = self.venue.next_deadline_ns()
        if due is None or due > at_ns:
            return self.arm(at_ns)
        reports = self.venue.on_time(at_ns)
        due = self.venue.next_deadline_ns()
        if due is not None and due <= at_ns:
            raise ValueError(f"挂单在 {due} 应已终结，撮合没有处理")
        self.reports(reports, at_ns)

    # 本方

    def delivery(self, at_ns, item) -> None:
        if isinstance(item, Report):
            evidence = self.account.on_report(item, at_ns)
            self.log(at_ns, "report", report=plain(item))
            self.evidence(at_ns, "report", evidence)
        else:
            evidence = self.account.on_account_event(item, at_ns)
            self.log(at_ns, "account_event", kind=str(item.kind), entity=list(item.entity), evidence_id=item.evidence_id)
            self.evidence(at_ns, "account_event", evidence)
        self.guard(at_ns, "report" if isinstance(item, Report) else "account_event")

    def guard(self, at_ns, cause: str) -> None:
        """账户自行核对停机条件，只能撤单。不经过策略，但同样计入计算延迟：核对也要时间，且撤得晚对本方不利。"""
        if (check := getattr(self.account, "on_clock", None)) is None:  # 见 GuardedAccount
            return
        gate = check(at_ns)
        if not isinstance(gate, GateResult):
            raise TypeError("账户核对没有返回 GateResult")
        if gate.rejections or not all(isinstance(s.body, CancelRequested) for s in gate.submissions):
            raise ValueError("账户核对只能撤单，不得发出新单或拒绝意图")
        for s in gate.submissions:  # 委托有限、每张的次数有限，所以自动撤单引出的回报链必然终止
            name = s.body.intent_id
            self.guarded[name] += 1
            if self.guarded[name] > self.c.max_guard_cancels:
                raise TooManyGuardCancels(f"委托 {name} 在 {at_ns} 第 {self.guarded[name]} 次自行撤单，超过限额 {self.c.max_guard_cancels}")
        if gate.submissions or gate.evidence:
            self.log(at_ns, "guard", cause=cause, submissions=plain(gate.submissions))
            self.evidence(at_ns, "guard", gate.evidence)
            self.send(gate.submissions, at_ns, at_ns)

    def evidence(self, at_ns, cause: str, rows) -> None:
        """紧跟在它所说明的那条记录之后。"""
        if rows:
            self.log(at_ns, "evidence", cause=cause, rows=plain(list(rows)))

    def decision(self, at_ns, index) -> None:
        self.guard(at_ns, "decision")
        state = self.visible(at_ns)
        account = self.account.view(at_ns)  # 账户出错须终止运行，不能算作策略放弃
        try:
            d = self.strategy.decide(Clock(at_ns, index, self.seeded("decision", index)), state, account, self.c.params)
            if not isinstance(d, Decision):
                raise TypeError("策略没有返回 Decision")
            if d.reason is not None and d.reason.startswith(STRATEGY_ERROR):
                raise ValueError(f"放弃原因不得以 {STRATEGY_ERROR} 开头，该前缀只表示策略出错")
        except Exception as e:  # noqa: BLE001 策略异常按放弃处理，不中断运行
            d = Decision.abstain(STRATEGY_ERROR + type(e).__name__)
            self.stats["strategy_errors"] += 1
        if not d.intents:
            self.log(at_ns, "decision", index=index, reason=d.reason, intents=[])
            return
        self.log(at_ns, "decision", index=index, reason=None, intents=plain(d.intents))
        gate = self.account.on_intents(d.intents, at_ns)
        self.log(at_ns, "gate", submissions=plain(gate.submissions), rejections=plain(gate.rejections))
        self.evidence(at_ns, "gate", gate.evidence)
        self.send(gate.submissions, at_ns, index)

    def send(self, submissions, at_ns, key: int) -> None:
        """key 与请求标识一起决定抖动：策略的请求用决策序号，账户核对用当时的时刻。"""
        self.match(submissions)
        state = self.visible(at_ns)
        for s in submissions:
            if s.entity[0] != self.c.environment:
                raise ValueError("请求的环境与运行不符")
            self.push(self.arrival_ns(at_ns, s.request_id, key), ARRIVAL, (s, self.decision_quote(state, s, at_ns)))

    def match(self, submissions) -> None:
        """同一委托的全部请求须同一市场、同一账户环境。在入队之前核对：委托可能还在途，撮合那时认不出错配。账户环境可以与行情环境不同。"""
        read = lambda body, name: body.get(name) if isinstance(body, Mapping) else getattr(body, name, None)  # noqa: E731
        rows = [(read(s.body, "intent_id"), (s.entity, read(s.body, "environment")), isinstance(s.body, CancelRequested)) for s in submissions]
        for name, where, is_cancel in rows:
            if name is not None and not is_cancel:
                self.ordered.setdefault(name, where)
        for name, where, is_cancel in rows:
            if is_cancel and name not in self.ordered:
                raise ValueError(f"撤单的委托 {name} 从未送出")  # 放行则先到的撤单与后来的同号委托说不清是否同一张
            if self.ordered.get(name, where) != where:
                raise ValueError(f"委托 {name} 的请求与原委托的市场或账户环境不符: {where} / {self.ordered[name]}")

    def arrival_ns(self, at_ns: int, request_id: str, key: int) -> int:
        return at_ns + self.c.latency.compute_ns + self.c.latency.send_ns + self.jitter("send", request_id, key)

    def visible(self, at_ns: int):
        return _visible_state(self.sources, self.c.environment, at_ns, self.c.latency.feed_stress_ns)

    def decision_quote(self, state, submission: Submission, at_ns) -> dict | None:
        if "book" not in self.sources:
            return None
        a = state.as_of((submission.entity[0], "book", submission.entity[1]), max_age_ns=None)
        return _quote(a.value, a.evidence_id, at_ns, a.reason, a.related_evidence)


def replay(config: ReplayConfig, events: Iterable[Event], sources: Mapping[str, AsOf], strategy: Strategy, venue: Venue, account: Account, *, feeds: Sequence[Feed] = ()) -> ReplayResult:
    """量大的行情用 feeds 边读边放，其余（结算、开收盘等）放在 events。同样的内容用哪种方式给出，结果与清单都相同。"""
    settings = {  # 先于一切组件调用与输入读取：组件可能在运行中改动自己的配置，清单须写初值
        **{k: plain(getattr(config, k)) for k in config.__dataclass_fields__},
        "strategy": {"id": strategy.strategy_id, "version": strategy.version, "config": plain(strategy.config)},
        **{k: {"type": f"{type(v).__module__}.{type(v).__qualname__}", "config": plain(v.config)} for k, v in (("venue", venue), ("account", account))},
        "source_sha256": source_sha256(),
        "schema": SCHEMA,
    }
    events = list(events)
    if any(x.entity[0] != config.environment for x in (*events, *feeds)):
        raise ValueError("输入混有其他环境的事件")
    if set(sources) != set(config.inputs):
        raise ValueError("可见数据源与输入摘要不一一对应")
    run = _Run(config, events, feeds, sources, strategy, venue, account)
    run.go()  # 先跑完：流式来源读尽之后才有摘要
    streams = {name: t.row() for name, t in sorted(run.digests.items()) if t.kinds}  # 空来源等于没有给出
    manifest = {
        **settings,
        "streams": streams,
        "events_sha256": digest(streams),
        "event_count": sum(t["count"] for t in streams.values()),
        "stream_order": stream_order(streams, config.tie_policy),
    }
    outcome = ({k: v for k, v in t.items() if k != "seq"} for t in run.trace if t["type"] in ("decision", "gate", "guard", "report"))
    return ReplayResult(manifest, lines_sha256([manifest]), tuple(run.trace), lines_sha256(run.trace), lines_sha256(outcome), dict(sorted(run.stats.items())))


@dataclass(frozen=True)
class TieSensitivity:
    results: Mapping[TiePolicy, ReplayResult]

    @property
    def identical(self) -> bool:
        return len({r.outcome_sha256 for r in self.results.values()}) == 1


def tie_sensitivity(run: Callable[[TiePolicy], ReplayResult]) -> TieSensitivity:
    """两种同刻规则各跑一遍。run 须每次新建撮合、账户与策略，否则第二次会接着第一次的状态。"""
    return TieSensitivity({p: run(p) for p in TiePolicy})
