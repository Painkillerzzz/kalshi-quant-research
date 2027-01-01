"""同一样本取规则变更的早晚两端各跑一遍后，逐单列出分歧。

两端只是敏感性情景：不从中择优，也不构成收益或成交的严格上下界。一次运行里所有市场取同一端，没有枚举各市场不同端的组合。
这里的不确定性只来自规则何时生效，与同刻次序、成交假设的不确定性分开报告。

成交、终态、资金是三条独立的时间线。成交与预留不由回报累加（回报可能重复或乱序送达，收到终态也不等于预留已释放），而由账户所收的事实从头重放得出。
事实须与同源入口在运行结束时记下的摘要相同，所以别的运行的事实，即使委托、成交、时刻都相同而只有费率、申请数量或后续改判不同，也会拒绝。
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import fields, replace

from kqr.ledger.book import Book
from kqr.ledger.types import CloseCorrected, FillBooking, Intent, LedgerEntry, OrderClosed, Reserve
from kqr.replay.engine import STRATEGY_ERROR, ReplayResult
from kqr.replay.provenance import Unverified, _intact, ledger_row, valid_runs
from kqr.replay.record import plain

SCHEMA = "edge-comparison/1"
_EVENTS = ("streams", "events_sha256", "event_count", "stream_order")
_INTENT = {f.name for f in fields(Intent)}
Facts = Iterable[tuple[object, int]]
Run = tuple[ReplayResult, Mapping, Facts]


def compare_edges(late: Run, early: Run) -> dict:
    """各为 `replay_from_books` 返回的结果与记录，加上该次运行的账户按次序所收的 (事实, 时刻)，依次为晚端与早端。两次运行除取哪一端外有任何不同即拒绝。

    differing 列出有任何不同的每张委托，两端并列；只有一端送出的，另一端为空。委托按意图号（即 client_order_id）对应，
    同号而内容不同的，在 fields 里以 intent.<字段> 逐项列出。valid_runs 为各端各市场有效的决策段，两端可以不同，某端始终没有有效规则也照常列出。
    strategy_errors 为各端策略出错的决策 [序号, 原因]，other_ages_ns 为策略查询盘口实际用过、却与登记不符的龄期上限。任一端有其一，
    attribution 即为 blocked：没有分歧可能只是两端同样出错。否则为 unproven 而不是可以归因，因为证据等级的来源还没有绑定（G5-EVAL-25）。
    """
    runs = {"late": late, "early": early}
    for name, (result, record, *_) in runs.items():
        _intact(result, record)
        if not record["rules"] or record["rules"]["edge"] != name:
            raise Unverified("须依次给出规则来源取早晚两端的运行，先晚端后早端")
    (a, x, *_), (b, y, *_) = late, early
    if any(x["rules"][k] != y["rules"][k] for k in ("changes_sha256", "markets")):
        raise Unverified("两端的撮合规则不是同一份合约目录")
    if _sample(a.manifest) != _sample(b.manifest) or any(x[k] != y[k] for k in ("books_sha256", "evidence_sha256", "windows", "coverage", "max_age_ns")):
        raise Unverified("两次运行不是同一样本：除规则取哪一端外，设定与输入须完全相同")
    orders = {name: _orders(*run) for name, run in runs.items()}
    names = sorted(orders["late"].keys() | orders["early"].keys())
    differing = []
    for name in names:
        one, two = (orders[e].get(name) for e in runs)
        if changed := _changed(one, two) if one and two else ["sent"]:
            differing.append({"intent_id": name, "fields": changed, "late": one, "early": two})
    errors = {name: [[t["index"], t["reason"]] for t in q.trace if t["type"] == "decision" and (t["reason"] or "").startswith(STRATEGY_ERROR)] for name, (q, *_) in runs.items()}
    ages = {name: [v for v in r["policy_ages_ns"] if v != r["max_age_ns"]] for name, (_, r, *_) in runs.items()}
    decided = [[(t["reason"], t["intents"]) for t in result.trace if t["type"] == "decision"] for result, *_ in runs.values()]
    return {
        "schema": SCHEMA, "changes_sha256": x["rules"]["changes_sha256"],
        **{name: {"replay_manifest_sha256": r["replay_manifest_sha256"], "trace_sha256": r["trace_sha256"], "rules_events_sha256": r["rules"]["events_sha256"],
                  "valid_runs": valid_runs(q, r, r["coverage"]), "strategy_errors": errors[name], "other_ages_ns": ages[name]} for name, (q, r, *_) in runs.items()},
        "attribution": "blocked" if any((*errors.values(), *ages.values())) else "unproven",
        "decisions": len(decided[0]), "decisions_differing": sum(p != q for p, q in zip(*decided, strict=True)),
        "orders": len(names), "differing": differing,
    }  # fmt: skip


def _sample(manifest: Mapping) -> dict:
    """清单中与取哪一端无关的部分。"""
    streams = {k: v for k, v in manifest["streams"].items() if not k.startswith("rules:")}
    return {k: v for k, v in manifest.items() if k not in _EVENTS} | {"streams": streams}


def _changed(one: dict, two: dict) -> list[str]:
    out = [f"intent.{k}" for k in one["intent"] if one["intent"][k] != two["intent"][k]]
    # 成交号由撮合按市场编排，别的委托多成交一笔就会错开，所以只比内容
    bare = lambda row: [{k: v for k, v in f.items() if k != "fill_id"} for f in row["fills"]]  # noqa: E731
    return out + [k for k in one if k != "intent" and (bare(one) != bare(two) if k == "fills" else one[k] != two[k])]


def _orders(result: ReplayResult, record: Mapping, facts: Facts) -> dict[str, dict]:
    """每张送出的委托的结果。

    ended 为交易所一侧终结的时刻，end_received 为本方首次收到终态的时刻。reservation 为账本为它占用的预留每次变动后的余额，
    按分录次序逐条保留，同一时刻可以有多条；peak_reserved 为其中最大的。
    hold 区分 never（从未占用，如唯一的纯平仓单）、held（仍占用）与 released；首次占用可以晚于送出，released 为最后一次归零的时刻，
    从未占用或仍占用的为空。yes_notional_e6 是成交价与数量之积，不是现金流。
    """
    book, times = _replayed(record, facts)
    if found := book.incidents():
        raise Unverified(f"账本有异常，成交或终态不能认定：{found[0].code} {found[0].detail}")
    sent, arrived, fills, ends = _told(result.trace)
    intents, accepted, views = book.intents(), book.accepted_fills(), {n: book.order(n) for n in book.intents()}
    if {n: plain(replace(i, count_e2=views[n].approved_e2)) for n, i in intents.items()} != {n: body for n, (_, _, body) in sent.items()}:
        raise Unverified("账本的委托与运行记录送出的不一致")
    if {k: _bare(plain(f)) for k, (f, _) in accepted.items()} != {k: body for k, (_, body) in fills.items()}:
        raise Unverified("账本的成交与运行记录送达的不一致")
    if times[Reserve] != {n: at for n, (_, at, _) in sent.items()} or times[FillBooking] != {k: at for k, (at, _) in fills.items()}:
        raise Unverified("账本预留或成交入账的时刻与运行记录不一致")
    for n, v in views.items():
        # 订单管理在凑满批准数量的那笔成交到达时即记终态，不等随后的终态回报
        full = max(fills[k][0] for k in v.fill_ids) if v.booked_e2 == v.approved_e2 else None
        told = (ends[n][0], ends[n][2]["filled_count_e2"]) if n in ends else (None, None)
        if (times[OrderClosed].get(n), v.final_e2) not in (told, (full, v.approved_e2)):
            raise Unverified("账本的终态或其时刻与运行记录送达的不一致")
    held, mine = _held(book.entries), defaultdict(list)
    for f, _ in accepted.values():
        mine[f.intent_id].append(f)
    out = {}
    for n, intent in intents.items():
        request, at, _ = sent[n]
        received, ended, body = ends.get(n, (None, None, {}))
        path = held.get(n, [])
        hold = "never" if not path else "held" if path[-1][1] else "released"
        out[n] = {
            "intent": plain(intent), "request_id": request, "approved_e2": views[n].approved_e2, "submitted_at_ns": at, "arrived_at_ns": arrived.get(request),
            "fills": [{"fill_id": f.fill_id, "yes_price_e4": f.yes_price_e4, "count_e2": f.count_e2, "exec_at_ns": f.exec_at_ns}
                      for f in sorted(mine[n], key=lambda f: (f.exec_at_ns, f.exec_seq, f.fill_id))],
            "filled_e2": sum(f.count_e2 for f in mine[n]), "yes_notional_e6": sum(f.count_e2 * f.yes_price_e4 for f in mine[n]),
            "end": body.get("reason"), "ended_at_ns": ended, "end_received_at_ns": received,
            "reservation": path, "peak_reserved_e6": max((v for _, v in path), default=0), "hold": hold, "released_at_ns": path[-1][0] if hold == "released" else None,
        }  # fmt: skip
    return out


def _held(entries: Iterable[LedgerEntry]) -> dict[str, list[list[int]]]:
    """各委托的预留每次变动后的 [时刻, 余额]，从未占用的不在其中。"""
    out = defaultdict(list)
    for e in entries:
        if e.cause_type in ("reserve", "release"):
            path = out[e.cause_id]
            path.append([e.at_ns, (path[-1][1] if path else 0) + sum(v for account, v in e.legs if account == "cash_reserved")])
    return dict(out)


def _replayed(record: Mapping, facts: Facts) -> tuple[Book, dict[type, dict[str, int]]]:
    """从头重放账户所收的事实，得出账本，以及各委托预留、成交入账、终态记下的时刻。"""
    if not (stated := record.get("ledger")):
        raise Unverified("这次运行没有留下账户事实的摘要，预留无从核对")
    facts, times = list(facts), {Reserve: {}, FillBooking: {}, OrderClosed: {}}
    book = Book(stated["environment"], stated["precision_e6"], stated["precision_verified"])
    for fact, at in facts:
        if book.apply(fact, at).status != "applied":
            continue
        match fact:
            case CloseCorrected():
                raise Unverified(f"账本有终态更正，运行记录里没有来源：{fact.intent_id}")
            case Reserve():
                times[Reserve][fact.intent.intent_id] = at
            case FillBooking():
                times[FillBooking][fact.fill.fill_id] = at
            case OrderClosed():
                times[OrderClosed][fact.intent_id] = at
    book.audit()
    if ledger_row(book, facts) != stated:
        raise Unverified("给出的账本事实不是这次运行留下的")
    return book, times


def _told(trace) -> tuple[dict, dict, dict, dict]:
    """运行记录里的送出、到达、成交与终态，重复的只取首次，同号而内容不同的拒绝。"""
    sent, arrived, fills, ends = {}, {}, {}, {}

    def first(table: dict, key: str, row: tuple, told: int) -> None:
        """row 自第 told 项起为内容，此前为时刻或请求号。"""
        if table.setdefault(key, row)[told:] != row[told:]:
            raise Unverified(f"{key} 先后两次的内容不一致")

    for t in trace:
        if t["type"] == "gate":
            for s in t["submissions"]:
                if s["body"].keys() == _INTENT:
                    first(sent, s["body"]["intent_id"], (s["request_id"], t["at_ns"], s["body"]), 2)
        elif t["type"] == "arrival":
            arrived.setdefault(t["request_id"], t["at_ns"])
        elif t["type"] == "report":
            r, body = t["report"], t["report"]["body"]
            if r["kind"] == "fill":
                first(fills, body["fill_id"], (t["at_ns"], _bare(body)), 1)
            elif r["kind"] in ("closed", "rejected"):
                first(ends, body["intent_id"], (t["at_ns"], r["occurred_at_ns"], _bare(body)), 1)
    return sent, arrived, fills, ends


def _bare(body: Mapping) -> dict:
    """同一事实可由不同传输送达，比较时不看证据号。"""
    return {k: v for k, v in body.items() if k != "evidence_id"}
