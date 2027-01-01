"""回放所用盘口的来源。

Event 与 sources 都可以由任何人构造：时刻范围成对且单调不等于有据，清单里的输入摘要也只是调用方的声明。
- replay_from_books  可信入口。自己打开标准层并核对摘要，撮合事件与策略所见的盘口都由它从同一份标准层给出；
                     撮合规则的变更事件由它从撮合自己的规则来源取出。
                     只有它能给出“决策与撮合同源”的记录。
- verify_book_events 事后只核对撮合事件。策略当时实际读了什么，事后无从得知，因此记录明确写为未核验。
- require_sample     评估入口在收入正式样本之前调用，核对同源记录、目标市场与挂单终点。
没有同源记录的运行只能作合成诊断，不得用于真实评估。记录本身不是签名，需要时以相同输入经入口重跑核对。
"""

from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields, replace
from pathlib import Path

from kqr.book.rules import BUILDER_SHA256
from kqr.book.store import BookStore
from kqr.book.types import WINDOW_SCHEMA, BookWindow
from kqr.core.canonical import digest
from kqr.core.visibility import Answer
from kqr.ledger.book import Book
from kqr.ledger.types import CancelRequested, encode
from kqr.replay.api import Account, AsOf, Event, Kind, Strategy, Venue
from kqr.replay.engine import ReplayConfig, ReplayResult, manifest_problem, replay
from kqr.replay.record import Tally, lines_sha256, plain
from kqr.replay.timeline import book_events, book_feed

RECORD_SCHEMA = "book-provenance/10"  # /2 及更早没有逐次决策的覆盖，/3 没有龄期上限，/4 没有策略实际使用的上限，/5 没有事后认证与构建规则，/6 没有撮合规则的来源，/7 没有账户事实的摘要，/8 没有策略逐次读到的盘口与逐笔，/9 的逐笔查询混淆了有无下限，不再接受


class Unverified(RuntimeError):
    pass


def _covered(w: BookWindow, start_ns: int, end_ns: int, latency) -> None:
    """窗口须盖住从首次决策到最后一次请求到达。挂单持续更久的，由调用方把窗口取到挂单结束。"""
    if w.start_ns > start_ns or w.end_ns <= end_ns - 1 + latency["compute_ns"] + latency["send_ns"] + latency["jitter_ns"]:
        raise Unverified(f"{w.market} 的窗口没有盖住从首次决策到最后一次请求到达")


def _record(**values) -> dict:
    record = {"schema": RECORD_SCHEMA, "builder_sha256": BUILDER_SHA256, **values}  # 标准层打开时已核对与此一致
    return record | {"record_sha256": digest(record)}


def ledger_digest(book: Book, facts: Iterable[tuple[object, int]]) -> str:
    """账本设定与它按次序收到的每条 (事实, 时刻) 的摘要，含申请原文与所用费率。研究导出用同一算法。"""
    return digest([[book.environment, book.precision, book.precision_verified], [[at, encode(f)] for f, at in facts]])


def ledger_row(book: Book, facts: Iterable[tuple[object, int]]) -> dict:
    """运行刚结束时由入口写下，事后给出的事实须与它相同，才能证明出自这次运行。"""
    return {
        "environment": book.environment, "precision_e6": book.precision, "precision_verified": book.precision_verified,
        "facts_sha256": ledger_digest(book, facts), "entries_sha256": lines_sha256(e.to_row() for e in book.entries),
    }  # fmt: skip


class VenueLog:
    """逐次决策记下撮合当时能否成交。相邻且相同的并为一段 [首次序号, 末次序号之后, 原因]。运行时与收样前的重建共用。"""

    def __init__(self, markets: Iterable[str], refused):
        self.rows: dict[str, list[list]] = {m: [] for m in markets}
        self._refused = refused

    def ask(self, index: int, at_ns: int) -> None:
        for m, rows in self.rows.items():
            reason = self._refused(m, at_ns)
            if rows and rows[-1][2] == reason:
                rows[-1][1] = index + 1
            else:
                rows.append([index, index + 1, reason])


def _mark(runs: list[list[int]], index: int) -> None:
    if runs and index <= runs[-1][1]:
        runs[-1][1] = max(runs[-1][1], index + 1)
    else:
        runs.append([index, index + 1])


def _ask(runs: list[list], index: int, back: int | None) -> None:
    """同一次决策查过几次的，给了下限的记回看最长的一次，是否另有没给下限的单独记，两者互不覆盖。"""
    longest, unbounded = back, back is None
    if runs and runs[-1][1] == index + 1:
        *_, was, had = last = runs[-1]
        longest, unbounded = max((x for x in (was, back) if x is not None), default=None), had or unbounded
        last[1] = index
        if last[0] == index:
            runs.pop()
    if runs and runs[-1][1:] == [index, longest, unbounded]:
        runs[-1][1] = index + 1
    else:
        runs.append([index, index + 1, longest, unbounded])


class _Watched:
    """记下策略查询盘口时实际用的龄期上限，与逐次决策读到了哪些市场的盘口、查询了哪些市场的逐笔，其余原样转交。引擎自己为成交归因所做的查询不经过这里。

    另在每次决策的当下问撮合：此刻到达的委托是否必然不能成交。
    停牌、收盘、规则、证据等级、撮合自己的簿与龄期都取它当时的实际状态，不看策略是否下单，也不在跑完后用终态推算。
    """

    def __init__(self, strategy: Strategy, log: VenueLog):
        self._strategy, self._log, self.ages = strategy, log, set()
        self.reads: dict[str, list[list[int]]] = {}  # 市场 → 读到盘口的各段 [首次序号, 末次序号之后)
        self.trades: dict[str, list[list]] = {}  # 市场 → 查询逐笔的各段 [首次序号, 末次序号之后, 给了下限的最长回看, 是否另有不给下限的]
        self.broken: Exception | None = None

    def __getattr__(self, name):
        return getattr(self._strategy, name)

    def decide(self, clock, state, account, params):
        try:
            self._log.ask(clock.decision_index, clock.now_ns)
        except Exception as e:  # 引擎把这里抛出的异常当作策略放弃，所以记下，跑完后再抛
            self.broken = self.broken or e
        ages, index, live = self.ages, clock.decision_index, [True]
        reads, trades, now = self.reads, self.trades, clock.now_ns

        def current():
            if not live:  # 读到的是旧时刻的内容，又无从记在哪次决策名下
                raise RuntimeError("这次决策已结束，不得再用它的视图")

        class State:
            __slots__ = ()

            def __getattr__(self, name):  # 其余查询原样交给引擎绑定好时刻的视图
                def call(*args, **kw):
                    current()
                    return getattr(state, name)(*args, **kw)
                current()
                getattr(state, name)  # 没有这项查询的当场报错
                return call

            def as_of(self, entity, *, max_age_ns, min_tier="V2"):
                current()
                answer = state.as_of(entity, max_age_ns=max_age_ns, min_tier=min_tier)
                if entity[1] == "book":
                    ages.add(max_age_ns)
                    if answer.ok:
                        _mark(reads.setdefault(entity[2], []), index)
                return answer

            def trades(self, market, *, since_ns=None):
                current()
                rows = state.trades(market, since_ns=since_ns)
                _ask(trades.setdefault(market, []), index, None if since_ns is None else now - since_ns)
                return rows

        try:
            return self._strategy.decide(clock, State(), account, params)
        finally:
            live.clear()


def _reason(a) -> str | None:
    return None if a.ok else ":".join(x for x in (a.reason, a.detail) if x)


def _coverage(books: BookStore, w: BookWindow, times: range, stress_ns: int, max_age_ns: int | None) -> list[list]:
    """逐次决策的盘口覆盖，相邻且相同的并为一段：[首次序号, 末次序号之后, 撮合是否可用, 策略看不到的原因, 计入龄期上限后策略不可用的原因, 实际读到的簿事后不获认证的原因]。没有读到的，后两项沿用前面的原因。

    撮合按交易所线判断，策略按收到时刻减去行情延迟压力查询，两者可以不同。各段合起来恰为全部决策，坏段不剔除。
    过期可以发生在没有任何更新的时候，所以有龄期上限时逐次查询。
    """
    out, entity = [], (books.environment, "book", w.market)
    turns = books.update_times(w.market, 0, max(times[-1] - stress_ns, 0) + 1)  # 可见状态只在这些时刻改变
    last = unlimited = None
    for i, t in enumerate(times):
        usable = bool((k := bisect_right(w.usable, t, key=lambda x: x[0])) and t < w.usable[k - 1][1])
        known = t - stress_ns
        if (turn := bisect_right(turns, known)) != last:
            last, unlimited = turn, books.as_of(entity, known, max_age_ns=None)
        got, hidden = unlimited, _reason(unlimited)
        if hidden is None and max_age_ns is not None:  # 与回放引擎的换算相同：龄期从决策时刻算，已含延迟压力。前一路过期时会改读后一路
            got = Answer(reason="stale") if max_age_ns < stress_ns else books.as_of(entity, known, max_age_ns=max_age_ns - stress_ns)
        unfit = _reason(got)
        doubt = unfit or books.lane_doubt(w.market, got.value.lane, known)  # 只问策略实际读到的那一路
        if out and out[-1][2:] == [usable, hidden, unfit, doubt]:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1, usable, hidden, unfit, doubt])
    return out


def _rules(venue: Venue, environment: str, sources: Mapping[str, AsOf]) -> tuple[list[Event], dict | None]:
    """撮合所用规则的变更事件与来源说明。撮合没有声明来源时两者为空，该次运行只能作诊断。"""
    source = getattr(venue, "rule_source", None)
    if source is None:
        return [], None
    if source.environment != environment:
        raise Unverified("撮合规则与回放的环境不同")
    if bad := sorted(n for n, s in sources.items() if (n == "contract" or hasattr(s, "contracts")) and getattr(s, "contracts", None) is not source.contracts):
        raise Unverified(f"策略所见的合约与撮合规则不是同一份合约目录：{', '.join(bad)}")
    events = source.events()
    return events, {"edge": str(source.edge), "markets": sorted(source.tickers), "events_sha256": lines_sha256(plain(e) for e in events), "changes_sha256": source.changes_sha256}


def replay_from_books(
    config: ReplayConfig, root: Path, books_sha256: str, markets: Iterable[str], until_ns: int, events: Iterable[Event],
    sources: Mapping[str, AsOf], strategy: Strategy, venue: Venue, account: Account, *, max_age_ns: int | None = None,
) -> tuple[ReplayResult, dict]:  # fmt: skip
    """由登记的标准层运行一次回放。events 与 sources 只给盘口以外的部分；盘口窗口为 [首次决策, until_ns)。

    venue 须由 SimVenue.from_contracts 构造才有规则来源：变更事件由这里取出，策略若查询合约须用同一份目录。没有来源的运行只能作诊断。
    config.inputs["book"] 可以不给，给了就须与实物相符。
    max_age_ns 为登记的盘口龄期上限，只用于判断覆盖，不约束策略的查询；策略实际用过的上限另记在 policy_ages_ns，收样时核对两者一致。
    """
    if max_age_ns is not None and (type(max_age_ns) is not int or max_age_ns < 0):
        raise ValueError("龄期上限须为非负整数")
    books = BookStore(root)  # 自己打开，不接受调用方已打开、可能被替换过内容的对象
    actual = books.manifest["books_sha256"]
    if actual != books_sha256 or config.inputs.get("book", actual) != actual:
        raise Unverified("声明的标准层摘要与实物不符")
    if config.environment != books.environment:
        raise Unverified("回放与标准层的环境不同")
    if "book" in sources:
        raise Unverified("策略所见的盘口只能由本入口给出")
    markets = sorted(markets)
    if len(set(markets)) != len(markets):
        raise ValueError("市场重复")
    others = list(events)
    if bad := sorted({e.stream for e in others if e.kind in (Kind.BOOK, Kind.BOOK_INVALID) or e.stream.startswith("book:")}):
        raise Unverified(f"盘口事件只能由本入口给出：{', '.join(bad)}")
    if bad := sorted({e.stream for e in others if e.kind is Kind.MARKET_RULES or e.stream.startswith("rules:")}):
        raise Unverified(f"规则变更事件只能由本入口给出：{', '.join(bad)}")
    changes_of_rules, rules = _rules(venue, config.environment, sources)
    windows, feeds = [], []
    for m in markets:
        w, changes = books.window(m, config.start_ns, until_ns)
        _covered(w, config.start_ns, config.end_ns, plain(config.latency))
        windows.append(w)
        feeds.append(book_feed((books.environment, m), changes))
    log = VenueLog(markets, venue.untradable if rules else lambda *_: "no_rule_source")
    watched = _Watched(strategy, log)
    result = replay(replace(config, inputs={**config.inputs, "book": actual}), [*others, *changes_of_rules], {**sources, "book": books}, watched, venue, account, feeds=feeds)
    if watched.broken is not None:
        raise watched.broken
    return result, _record(
        policy_book="same_store", books_sha256=actual, evidence_sha256=books.manifest.get("evidence_sha256"), windows=[plain(w) for w in windows], replay_manifest_sha256=result.manifest_sha256,
        trace_sha256=result.trace_sha256, unverified_streams=sorted({e.stream for e in others}), unverified_sources=sorted(sources),
        coverage={w.market: _coverage(books, w, config.decision_times(), config.latency.feed_stress_ns, max_age_ns) for w in windows}, max_age_ns=max_age_ns,
        policy_ages_ns=sorted(watched.ages, key=lambda x: (x is not None, x or 0)), rules=rules,
        venue_coverage=log.rows, policy_reads=dict(sorted(watched.reads.items())), policy_trades=dict(sorted(watched.trades.items())),
        ledger=ledger_row(account.ledger, account.facts()) if callable(getattr(account, "facts", None)) else None,  # 见 RecordedAccount
    )  # fmt: skip


def verify_book_events(manifest: Mapping, books: BookStore, windows: Sequence[BookWindow]) -> dict:
    """事后核对撮合事件出自该标准层。manifest 为回放清单。任何一处不符即抛出 Unverified。

    由标准层按裁窗清单逐市场重取一遍，算出来源摘要与清单比对，不需要保留当时的事件。清单声明的策略盘口摘要须一致，但声明不能证明实际读取的内容。
    """
    if problem := manifest_problem(manifest):
        raise Unverified(problem)
    streams = dict(manifest["streams"])
    if manifest["environment"] != books.environment:
        raise Unverified("回放与标准层的环境不同")
    if manifest["inputs"].get("book") != books.manifest["books_sha256"]:
        raise Unverified("清单声明的策略盘口不是这份标准层")
    if len({w.market for w in windows}) != len(windows):
        raise Unverified("同一市场给出了多份裁窗清单")
    for w in windows:
        if w.schema != WINDOW_SCHEMA:
            raise Unverified(f"{w.market} 的裁窗清单格式不是 {WINDOW_SCHEMA}")
        if w.books_sha256 != books.manifest["books_sha256"]:
            raise Unverified(f"{w.market} 的裁窗清单出自另一份标准层")
        again, changes = books.window(w.market, w.start_ns, w.end_ns)
        if again != w:
            raise Unverified(f"{w.market} 的裁窗清单与标准层重算的结果不符")
        _covered(w, manifest["start_ns"], manifest["end_ns"], manifest["latency"])
        want = Tally(book_events((books.environment, w.market), changes))
        if streams.pop(f"book:{w.market}", None) != (want.row() if want.kinds else None):
            raise Unverified(f"{w.market} 的盘口事件与标准层按裁窗清单重算的结果不符")
    if bad := sorted(name for name, row in streams.items() if row["kinds"].keys() & {Kind.BOOK, Kind.BOOK_INVALID}):
        raise Unverified(f"盘口事件没有对应的裁窗清单：{', '.join(bad)}")
    return _record(
        policy_book="unverified", books_sha256=books.manifest["books_sha256"], windows=[plain(w) for w in sorted(windows, key=lambda w: w.market)],
        replay_manifest_sha256=lines_sha256([manifest]), unverified_streams=sorted(streams), unverified_sources=sorted(manifest["inputs"]),
    )  # fmt: skip


def _effective(usable: bool, hidden: str | None, unfit: str | None, doubt: str | None) -> bool:
    return usable and hidden is None and unfit is None and doubt is None


def _intact(result: ReplayResult, record: Mapping) -> int:
    """记录完好、属于这次运行，且各市场的覆盖恰为全部决策。返回决策次数，由运行清单推出，不取自覆盖记录。"""
    stated = {k: v for k, v in record.items() if k != "record_sha256"}
    if digest(stated) != record.get("record_sha256") or record.get("policy_book") != "same_store":
        raise Unverified("没有完好的同源记录")
    if stated["schema"] != RECORD_SCHEMA or any(w["schema"] != WINDOW_SCHEMA for w in stated["windows"]):
        raise Unverified(f"同源记录格式不是 {RECORD_SCHEMA}")
    if record["builder_sha256"] != BUILDER_SHA256:
        raise Unverified("同源记录所用盘口的构建规则与当前代码不同，须由原始段重建后重跑")
    if (record["replay_manifest_sha256"], record["trace_sha256"]) != (lines_sha256([result.manifest]), lines_sha256(result.trace)):
        raise Unverified("同源记录不属于这次运行")
    total = len(range(*(result.manifest[k] for k in ("start_ns", "end_ns", "step_ns"))))
    if record["coverage"].keys() != {w["market"] for w in record["windows"]}:
        raise Unverified("覆盖记录与盘口窗口的市场不一致")
    if record["venue_coverage"].keys() != record["coverage"].keys():
        raise Unverified("撮合的覆盖记录与盘口窗口的市场不一致")
    for m, rows in record["venue_coverage"].items():
        at = 0
        for row in rows:
            if len(row) != 3 or any(type(x) is not int for x in row[:2]) or row[2] is not None and (type(row[2]) is not str or not row[2]):
                raise Unverified(f"{m} 的撮合覆盖记录字段不合法")
            if row[0] != at or row[1] <= at:
                raise Unverified(f"{m} 的撮合覆盖记录有缺段、重叠或空段")
            at = row[1]
        if at != total:
            raise Unverified(f"{m} 的撮合覆盖记录止于第 {at} 次决策，运行共 {total} 次")
    for m, rows in record["coverage"].items():
        at = 0
        for row in rows:
            if len(row) != 6 or any(type(x) is not int for x in row[:2]) or type(row[2]) is not bool or any(x is not None and (type(x) is not str or not x) for x in row[3:]):
                raise Unverified(f"{m} 的覆盖记录字段不合法")
            if row[0] != at or row[1] <= at or row[3] is not None and None in row[4:] or row[4] is not None and row[5] is None:
                raise Unverified(f"{m} 的覆盖记录有缺段、重叠、空段或自相矛盾")
            at = row[1]
        if at != total:
            raise Unverified(f"{m} 的覆盖记录止于第 {at} 次决策，运行共 {total} 次")
    for name, size in (("policy_reads", 2), ("policy_trades", 4)):
        for m, runs in record[name].items():
            at = 0
            for run in runs:
                if len(run) != size or any(type(x) is not int for x in run[:2]) or not at <= run[0] < run[1] <= total or size == 4 and (type(run[3]) is not bool or type(run[2]) is not int and (run[2] is not None or not run[3])):
                    raise Unverified(f"{m} 的策略读取记录不合法")
                at = run[1]
    return total


def require_sample(result: ReplayResult, record: Mapping, targets: Iterable[str], *, evidence_sha256: str, joint: bool = False, allow_empty: bool = False) -> None:
    """评估把一次运行收入正式样本之前的核对，不符即抛出 Unverified。

    同源记录只证明盘口的来源，不证明参评市场都有盘口。这里要求：
    - 记录完好、与运行相符，覆盖恰为全部决策；策略查询盘口用的龄期上限与登记的一致。
    - 盘口由当前的构建规则生成，且出自 evidence_sha256 所指的原始输入。它取自登记，与同一批原始段的质量报告（kqr.build）中的同名字段相同；没有给出输入证据的库不收。
    - 没有一次决策因策略出错而放弃，否则出错会被当作没有交易。
    - 目标市场非空（allow_empty 时可以为空，此时不得有任何请求，缺失由调用方计入分母），逐一有窗口，且至少一次决策时撮合可以成交、有可用盘口、策略也看得到、未过期且事后获认证，否则没有数据会被当作没有交易。
      须同时持有多个市场的策略由调用方给 joint=True，要求至少一次决策时各目标同时有效。
    - 每个目标市场的撮合规则都有来源，变更事件与撮合所用的是同一份。在名单内不等于有规则，逐次决策的可用与否另见 venue_coverage，它还含停牌、收盘与撮合自己的快照龄期。取早端还是晚端记在 rules 中，单独一端只是敏感性情景。
    - 每个下单请求都出自当次决策读到过该市场盘口的策略。没有读到而下单，依据只能来自别处，逐次决策的覆盖便说明不了它。撤单不受此限。
    - 凡有请求到达的市场都在目标之内；每个请求都有回报，已受理的都已终结，且都发生在该市场的窗口之内。
      撤单成功的终态记在原委托名下，撤单请求自己可以没有回报。
    """
    total = _intact(result, record)
    if not evidence_sha256 or record["evidence_sha256"] != evidence_sha256:
        raise Unverified("盘口的输入证据与登记的不符")
    if failed := next((t for t in result.trace if t["type"] == "decision" and str(t["reason"]).startswith("strategy_error:")), None):
        raise Unverified(f"第 {failed['index']} 次决策策略出错（{failed['reason']}），不能当作没有交易")
    if other := [x for x in record["policy_ages_ns"] if x != record["max_age_ns"]]:
        raise Unverified(f"策略查询盘口用的龄期上限 {other} 与登记的 {record['max_age_ns']} 不一致")
    targets, windows = set(targets), {w["market"]: w for w in record["windows"]}
    if not targets and not allow_empty:
        raise Unverified("没有目标市场")
    if missing := sorted(targets - set(windows)):
        raise Unverified(f"目标市场没有盘口窗口：{', '.join(missing)}")
    if record["rules"] is None:
        raise Unverified("撮合规则没有可核对的来源")
    if missing := sorted(targets - set(record["rules"]["markets"])):
        raise Unverified(f"规则来源没有覆盖目标市场：{', '.join(missing)}")
    reports, cancels, cancel_fields = {}, set(), {f.name for f in fields(CancelRequested)}
    for t in result.trace:
        if t["type"] == "report":
            reports.setdefault(t["report"]["request_id"], []).append(t["report"])
        elif t["type"] in ("gate", "guard"):  # guard 为账户自行撤单
            cancels |= {s["request_id"] for s in t["submissions"] if s["body"].keys() == cancel_fields}
    for t in result.trace:
        if t["type"] != "arrival":
            continue
        market, got = t["entity"][1], reports.get(t["request_id"], [])
        if market not in targets:
            raise Unverified(f"{market} 有请求到达，却不在目标市场之内")
        kinds = {r["kind"] for r in got}
        if not got and t["request_id"] not in cancels or "accepted" in kinds and "closed" not in kinds:
            raise Unverified(f"请求 {t['request_id']} 没有终结")
        if max([t["at_ns"], *(r["occurred_at_ns"] for r in got)]) >= windows[market]["end_ns"]:
            raise Unverified(f"请求 {t['request_id']} 在 {market} 的窗口之外才终结")
    if empty := sorted(m for m in targets if not _joint(record, {m}, total)["joint"]):
        raise Unverified(f"目标市场没有一次决策既可撮合、策略又看得到未过期且获认证的可用盘口：{', '.join(empty)}")
    if joint and not _joint(record, targets, total)["joint"]:
        raise Unverified("没有一次决策时各目标市场同时有效")
    for at_ns, index, market in orders(result):
        runs = record["policy_reads"].get(market, [])
        if not (k := bisect_right(runs, index, key=lambda x: x[0])) or index >= runs[k - 1][1]:
            raise Unverified(f"第 {index} 次决策（{at_ns}）向 {market} 下单，当次却没有读到它的盘口")


def orders(result: ReplayResult) -> list[tuple[int, int, str]]:
    """策略送出的各个下单请求：(决策时刻, 决策序号, 市场)，不含撤单。"""
    cancel, m = {f.name for f in fields(CancelRequested)}, result.manifest
    return [(t["at_ns"], (t["at_ns"] - m["start_ns"]) // m["step_ns"], s["entity"][1])
            for t in result.trace if t["type"] == "gate" for s in t["submissions"] if s["body"].keys() != cancel]  # fmt: skip


def joint_coverage(result: ReplayResult, record: Mapping, targets: Iterable[str]) -> dict:
    """各目标在同一次决策时都有效（撮合当时可以成交、盘口可供撮合、策略看得到、未过期且事后获认证）的各段 [首次序号, 末次序号之后) 与次数。分母为全部决策，不剔除缺腿的。"""
    return _joint(record, set(targets), _intact(result, record))


def valid_runs(result: ReplayResult, record: Mapping, targets: Iterable[str]) -> dict[str, list[list[int]]]:
    """各目标市场各自有效的决策序号段 [首次, 末次之后)，只核验一次。没有有效决策的市场给出空列表，由调用方计入分母。"""
    targets, total = set(targets), _intact(result, record)
    if not targets:
        raise Unverified("目标市场为空或没有覆盖记录")
    return {m: _joint(record, {m}, total)["runs"] for m in sorted(targets)}


def _joint(record: Mapping, targets: set[str], total: int) -> dict:
    if not targets or not targets <= record["coverage"].keys():
        raise Unverified("目标市场为空或没有覆盖记录")
    lost = Counter()  # 差分：每个序号上无效的项数，为零才是各目标都有效
    for m in targets:
        for a, b, *row in record["coverage"][m]:
            if not _effective(*row):
                lost[a] += 1
                lost[b] -= 1
        for a, b, reason in record["venue_coverage"][m]:  # 与盘口重叠的各计一次，只用来判断是否为零
            if reason is not None:
                lost[a] += 1
                lost[b] -= 1
    runs, bad, start = [], 0, 0
    for i in sorted(lost):
        if not bad and i > start:
            runs.append([start, i])
        bad, start = bad + lost[i], i
    if start < total:
        runs.append([start, total])
    return {"decisions": total, "joint": sum(b - a for a, b in runs), "runs": runs}
