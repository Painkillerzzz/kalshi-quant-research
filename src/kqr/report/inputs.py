"""报告输入格式 report-input/4，兼容读取 /1 至 /3。看板只认这里定义的四份输入，格式不符即拒绝，不猜测、不补零。

采集页直接读 kqr.build 的输出。其余三份由回放、研究评估、账本各自导出，字段说明见 docs/report-input.md。
金额、价格、数量一律整数定点（_e6、_e4、_e2），概率与分数为十进制文本，时间为 UTC 纳秒整数。
每条记录带 evidence_id，必须能在同一份输入的 evidence 中找到。
"""

import copy
import re
from decimal import Decimal

from kqr.core.canonical import digest

VERSION, V3, V2, V1 = "report-input/4", "report-input/3", "report-input/2", "report-input/1"
OLD = (V1, V2, V3)  # 由旧到新
ENVIRONMENTS = ("synthetic", "replay", "paper", "demo", "prod")
MARKETS = {"synthetic": ("synthetic",), "replay": ("prod", "demo", "paper", "synthetic"), "paper": ("prod", "demo", "paper", "synthetic"), "demo": ("demo",), "prod": ("prod",)}  # 账户环境 → 可以搭配的行情环境
V1_ALERT_KINDS = {
    "backlog": "本地积压", "gap": "断档", "clock_drift": "时钟漂移", "rule_change": "规则变更", "ledger_mismatch": "资金差异",
    "unknown_order": "未知订单", "damaged_segment": "损坏段", "snapshot_mismatch": "快照不一致", "rejected_record": "记录被隔离",
    "late_connection": "旧连接迟到", "check_failed": "检查未通过", "external_missing": "外部数据缺失", "maker_unmodeled": "挂单成交未建模",
}  # fmt: skip
ALERT_KINDS = V1_ALERT_KINDS | {
    "ledger_incident": "账本隔离事实",
    # 以下由订单管理产生，名称与 docs/oms.md 第 6 节相同
    "unknown_order_overdue": "未知订单超时", "fills_missing": "成交未到齐", "duplicate_external_order": "重复外部订单", "order_resurfaced": "订单重现",
    "order_mismatch": "订单内容不符", "foreign_order": "外来订单", "fill_unmatched": "成交无对应订单", "fill_invalid": "成交不合法", "fill_conflict": "成交内容冲突",
    "fill_not_booked": "成交未入账", "fill_after_close": "终态后成交", "reconcile_mismatch": "对账不符", "daily_loss": "单日亏损超限", "drawdown": "回撤超限", "loss_unknown": "亏损无法估值",
    "manual_halt": "人工停机", "ledger_failed": "账本作废", "ledger_rejected": "账本拒收", "cancel_unconfirmed": "撤单未确认", "fee_invalid": "费率无效",
    "oms_other": "订单管理其他告警",
}  # fmt: skip
GRADES = ("unusable", "A", "B", "C")  # 从低到高
SCENARIOS = ("base", "latency_x2", "visible_size_half", "worse_one_tick", "joint")
V1_SCENARIOS = {"base": "base", "delay_x2": "latency_x2", "depth_half": "visible_size_half", "adverse_tick": "worse_one_tick", "joint": "joint"}  # 含义未变，只是改名
LIVE_STATES = ("pending", "open", "partially_filled", "cancel_pending", "closing", "disputed", "unknown")  # 没有确定的终态，不算未成交机会
ORDER_STATES = (*LIVE_STATES, "filled", "canceled", "rejected")
V3_REASON_SOURCES = {"venue_report": "回报已核对", "venue_record": "仅见于撮合记录，未核对", "order_management": "订单管理"}
REASON_SOURCES = V3_REASON_SOURCES | {"replay_trace": "由回放记录推出"}
ENDS = {"filled": ("filled",), "canceled": ("cancelled", "expired", "ioc_remainder", "fok_unfilled"), "rejected": ("rejected",)}  # 已了结的状态 → 账本终态原因
V2_ORDER_STATES = tuple(s for s in ORDER_STATES if s != "disputed")
V1_ORDER_STATES = tuple(s for s in V2_ORDER_STATES if s not in ("cancel_pending", "closing"))
ACCOUNTS = ("cash_available", "cash_reserved", "position_cost", "fees", "settlement", "realized_pnl", "external_flow", "adjustment")
CAUSES = ("fill", "fee", "reserve", "release", "settlement", "correction", "external_flow", "adjustment")


class InputRejected(ValueError):
    pass


# ---- 小型结构核对：每个判定函数接收 (值, 路径)，不符即抛出 ----


def _fail(path, why):
    raise InputRejected(f"{path}: {why}")


def sha256_hex(v, p):
    if not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v):
        _fail(p, "须为 64 位十六进制摘要")


def text(v, p):
    if not isinstance(v, str) or not v.strip():
        _fail(p, "须为非空文本")


def integer(lo=None, hi=None):
    def check(v, p):
        if type(v) is not int or (lo is not None and v < lo) or (hi is not None and v > hi):
            _fail(p, f"须为整数，范围 [{lo}, {hi}]")

    return check


def decimal(lo=None, hi=None):
    def check(v, p):
        if not isinstance(v, str) or not re.fullmatch(r"-?[0-9]+(\.[0-9]+)?", v) or (lo is not None and Decimal(v) < lo) or (hi is not None and Decimal(v) > hi):
            _fail(p, f"须为十进制文本，范围 [{lo}, {hi}]")

    return check


def one_of(*options):
    def check(v, p):
        if not isinstance(v, str) or v not in options:
            _fail(p, f"须为 {options} 之一")

    return check


def boolean(v, p):
    if type(v) is not bool:
        _fail(p, "须为布尔值")


def maybe(inner):
    return lambda v, p: None if v is None else inner(v, p)


def many(inner, least=0):
    def check(v, p):
        if not isinstance(v, list) or len(v) < least:
            _fail(p, f"须为至少 {least} 项的列表")
        for i, x in enumerate(v):
            inner(x, f"{p}[{i}]")

    return check


def table(**fields):
    """字段集合须完全相同：缺字段与多字段都拒绝，可空字段须显式写 null。"""

    def check(v, p):
        if not isinstance(v, dict):
            _fail(p, "须为对象")
        if set(v) != set(fields):
            _fail(p, f"缺 {sorted(set(fields) - set(v))}，多 {sorted(set(v) - set(fields))}")
        for k, inner in fields.items():
            inner(v[k], f"{p}.{k}")

    return check


NS, COUNT = integer(0), integer(0)
PRICE, SIDE = integer(0, 10_000), one_of("yes", "no")
UNIT = decimal(0, 1)

EVIDENCE = table(evidence_id=text, kind=text, ref=text, sha256=maybe(text))


def _schemas(version: str) -> dict:
    """/2 比 /1 多：告警的订单号与种类、原因来源、情景改名、两个订单状态、未到达交易所的订单可无等级。/3 再多：终态依据与 `disputed` 状态。/4 再多：转换所据的原件、账户页的行情环境。"""
    old = version == V1
    states = {V1: V1_ORDER_STATES, V2: V2_ORDER_STATES}.get(version, ORDER_STATES)
    CLOSURE = maybe(table(reason=text, filled_e2=COUNT, evidence_id=text, claims=many(table(filled_e2=COUNT, reason=maybe(text), evidence_id=text))))
    ALERT = table(kind=one_of(*(V1_ALERT_KINDS if old else ALERT_KINDS)), **({} if old else {"order_id": maybe(text)}), severity=one_of("warning", "serious", "critical"), markets=many(text), start_ns=NS, end_ns=maybe(NS), effect=text, recovery_evidence_id=maybe(text), evidence_id=text)
    ORIGIN = {} if old else {"converted_from": maybe(one_of(*(v for v in OLD if v < version)))}
    if version == VERSION:
        ORIGIN["source"] = maybe(table(schema_version=one_of(*OLD), sha256=sha256_hex))
    COMMON = {"schema_version": one_of(version), **ORIGIN, "environment": one_of(*ENVIRONMENTS), "run_id": text, "evidence": many(EVIDENCE), "alerts": many(ALERT)}

    REPLAY = table(
        **COMMON,
        section=one_of("replay"),
        manifest=table(manifest_sha256=text, code_version=text, seed=integer(), same_time_order=text, latency=text, depth_haircut=text, start_ns=NS, end_ns=NS, evidence_id=text),
        spans=many(table(market=text, start_ns=NS, end_ns=NS, grade=one_of(*GRADES), state=one_of("valid", "gap", "resync", "maintenance", "not_open"), evidence_id=text)),
        funnel=many(table(stage=one_of("decision", "abstained", "intent", "approved", "reduced", "rejected", "filled", "partially_filled", "unfilled"), reason=maybe(text), **({} if old else {"reason_source": maybe(one_of(*(REASON_SOURCES if version == VERSION else V3_REASON_SOURCES)))}), count=COUNT, evidence_id=text)),
        checks=many(table(name=text, status=one_of("pass", "fail", "not_run"), detail=text, evidence_id=text)),
        excluded=many(table(market=text, reason=text, evidence_id=text)),
    )

    SCORE = {"n": COUNT, "groups": COUNT, "brier": maybe(UNIT), "log_loss": maybe(decimal(0))}
    MODEL = table(
        **COMMON,
        section=one_of("model"),
        evaluations=many(table(
            model=text, version=text, series=text, role=one_of("baseline", "candidate"), split=one_of("train", "validation", "test", "blind"),
            start_ns=NS, end_ns=NS, **SCORE, brier_low=maybe(UNIT), brier_high=maybe(UNIT), alpha=maybe(UNIT), effective=maybe(decimal(0)), attempts=integer(1), corrected_for=integer(1), evidence_id=text,
            coverage=maybe(UNIT), skipped=many(table(reason=text, count=COUNT)), exploratory=boolean, clipped=maybe(COUNT), verdict=maybe(text),
            comparison=maybe(table(baseline=text, n=COUNT, only_model=COUNT, only_baseline=COUNT, brier_diff=decimal(-1, 1), low=maybe(decimal()), high=maybe(decimal()), evidence_id=text)),
            strata=many(table(name=text, **SCORE, evidence_id=text)),
            reliability=many(table(low=UNIT, high=UNIT, n=COUNT, mean_predicted=maybe(UNIT), observed=maybe(UNIT), evidence_id=text)),
        )),
    )  # fmt: skip

    QUOTE = maybe(table(yes_bid_e4=PRICE, yes_ask_e4=PRICE, at_ns=NS, evidence_id=text))
    LEG = table(account=one_of(*ACCOUNTS), debit_e6=COUNT, credit_e6=COUNT)
    ACCOUNT = table(
        **COMMON,
        section=one_of("account"),
        **({"market_environment": maybe(one_of(*MARKETS["replay"]))} if version == VERSION else {}),
        lot_method=one_of("fifo"),
        scenario=one_of(*(V1_SCENARIOS if old else SCENARIOS)),
        certification_issues=many(text),
        scenario_results=many(table(scenario=one_of(*(V1_SCENARIOS if old else SCENARIOS)), grade=one_of(*GRADES), net_e6=integer(), evidence_id=text)),
        entries=many(table(entry_id=text, cause_type=one_of(*CAUSES), cause_id=text, evidence_id=text, exchange_index=COUNT, at_ns=NS, legs=many(LEG, 2), reverses=maybe(text))),
        orders=many(table(
            order_id=text, market=text, side=SIDE, qty_e2=integer(1), limit_yes_price_e4=PRICE, state=one_of(*states), unfilled_reason=maybe(text), **({} if old else {"unfilled_reason_source": maybe(one_of(*V3_REASON_SOURCES))}),
            **({"closure": CLOSURE} if version in (V3, VERSION) else {}), unfilled_model_e2=COUNT, grade=one_of(*GRADES) if old else maybe(one_of(*GRADES)), maker_unmodeled=boolean,
            decided_at_ns=NS, arrived_at_ns=maybe(NS), decision_quote=QUOTE, arrival_quote=QUOTE, evidence_id=text,
        )),
        fills=many(table(fill_id=text, order_id=text, market=text, side=SIDE, qty_e2=integer(1), yes_price_e4=PRICE, level_yes_price_e4=PRICE, trade_fee_e6=COUNT, rounding_e6=COUNT, rebate_e6=COUNT, at_ns=NS, evidence_id=text)),
        settlements=many(table(settlement_id=text, market=text, yes_value_e4=PRICE, announced_at_ns=NS, paid_at_ns=maybe(NS), supersedes=maybe(text), evidence_id=text)),
        positions=many(table(market=text, side=SIDE, qty_e2=integer(1), cost_e6=COUNT, value_low_e6=COUNT, value_high_e6=COUNT, at_ns=NS, evidence_id=text)),
        equity=many(table(at_ns=NS, cash_available_e6=integer(), cash_reserved_e6=integer(), equity_low_e6=integer(), equity_high_e6=integer(), evidence_id=text)),
    )  # fmt: skip
    return {"replay": REPLAY, "model": MODEL, "account": ACCOUNT}


SECTIONS = {v: _schemas(v) for v in (*OLD, VERSION)}
KEYS = {"entries": "entry_id", "orders": "order_id", "fills": "fill_id", "settlements": "settlement_id", "evidence": "evidence_id"}


def _walk(v, path=""):
    if isinstance(v, dict):
        for k, x in v.items():
            if k in ("evidence_id", "recovery_evidence_id") and x is not None:
                yield f"{path}.{k}", x
            else:
                yield from _walk(x, f"{path}.{k}")
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from _walk(x, f"{path}[{i}]")


def _from_v1(data: dict) -> dict:
    """情景改名，补上旧版没有的字段；转换来源写进结果，页面会注明。"""
    data = copy.deepcopy(data) | {"schema_version": V2, "converted_from": V1}
    for a in data["alerts"]:
        a["order_id"] = None
    if data["section"] == "replay":
        for f in data["funnel"]:
            f["reason_source"] = None
    if data["section"] == "account":
        for r in (data, *data["scenario_results"]):
            r["scenario"] = V1_SCENARIOS[r["scenario"]]
        for o in data["orders"]:
            o["unfilled_reason_source"] = None
    return data


def _from_v2(data: dict) -> dict:
    data = copy.deepcopy(data) | {"schema_version": V3, "converted_from": data["converted_from"] or V2}
    for o in data.get("orders", []):
        o["closure"] = None
    return data


def _from_v3(data: dict) -> dict:
    data = copy.deepcopy(data) | {"schema_version": VERSION, "converted_from": data["converted_from"] or V3}
    return data | ({"market_environment": None} if data["section"] == "account" else {})


def _convert(data: dict) -> dict:
    """逐版转换，并记下实际读到的是哪一份：版号与内容摘要。`converted_from` 更早的，只是那份文件自称。"""
    source = {"schema_version": data["schema_version"], "sha256": digest(data)}
    for version, step in ((V1, _from_v1), (V2, _from_v2), (V3, _from_v3)):
        if data["schema_version"] == version:
            data = step(data)
    return data | {"source": source}


def _check_origin(name: str, data: dict) -> None:
    """抹去或只写一半转换标记的拒绝。没有标记即为原生文件，每个未成交原因都须注明来源，所以抹去标记不能使旧原因显得已核对。"""
    claimed, source = data["converted_from"], data["source"]
    if (claimed is None) != (source is None) or source and OLD.index(claimed) > OLD.index(source["schema_version"]):
        _fail(name, "转换来源不完整或自相矛盾")
    if claimed is None:
        for o in data.get("orders", []):
            if o["unfilled_reason"] and not o["unfilled_reason_source"]:
                _fail(f"{name}.orders", f"订单 {o['order_id']} 的原因没有注明来源")
        for f in data.get("funnel", []):
            if f["stage"] in ("partially_filled", "unfilled") and f["reason"] and not f["reason_source"]:
                _fail(f"{name}.funnel", f"{f['stage']} 的原因 {f['reason']} 没有注明来源")


def check_section(name: str, data: dict) -> dict:
    """核对结构、主键唯一、证据可解析、区间不倒置与跨表引用。旧版先按旧格式核对，再转成新版副本返回，不改动传入对象。"""
    version = data.get("schema_version") if isinstance(data, dict) else None
    if version not in (*OLD, VERSION):
        _fail(f"{name}.schema_version", f"不支持的格式版本 {version!r}，只读 {'、'.join((*OLD, VERSION))}")
    SECTIONS[version][name](data, name)
    if version != VERSION:
        data = _convert(data)
        SECTIONS[VERSION][name](data, name)
    for rows, key in KEYS.items():
        seen = set()
        for r in data.get(rows, []):
            if r[key] in seen:
                _fail(f"{name}.{rows}", f"{key} 重复: {r[key]}")
            seen.add(r[key])
    known = {e["evidence_id"] for e in data["evidence"]}
    for path, ref in _walk({k: v for k, v in data.items() if k != "evidence"}):
        if ref not in known:
            _fail(name + path, f"证据 {ref} 不在 evidence 中")
    for rows in ("alerts", "spans", "evaluations"):
        for r in data.get(rows, []):
            if r["end_ns"] is not None and r["end_ns"] < r["start_ns"]:
                _fail(f"{name}.{rows}", "结束早于开始")
    if name == "account":
        _check_account(data)
    if name == "model":
        _check_model(data)
    if name == "replay":
        _check_spans(data)
        for f in data["funnel"]:
            if f["reason_source"] and not f["reason"]:
                _fail("replay.funnel", f"{f['stage']} 有原因来源而没有原因")
    _check_origin(name, data)
    return data


def _check_model(data):
    for i, v in enumerate(data["evaluations"]):
        numbers = [v[k] for k in ("brier", "log_loss", "brier_low", "brier_high", "effective", "coverage", "clipped", "comparison")]
        if v["split"] == "blind":  # 盲测只公布结论，数字封存
            if v["verdict"] is None or any(x is not None for x in numbers) or v["strata"] or v["reliability"] or v["skipped"]:
                _fail(f"model.evaluations[{i}]", "盲测只能给出结论，不得带数字")
        elif v["verdict"] is not None or v["coverage"] is None:
            _fail(f"model.evaluations[{i}]", "非盲测须给出覆盖率，且不得带盲测结论")
        if None not in (v["brier_low"], v["brier_high"]) and (v["alpha"] is None or Decimal(v["brier_low"]) > Decimal(v["brier_high"])):
            _fail(f"model.evaluations[{i}]", "区间缺显著性水平或上下界颠倒")


def _check_spans(data):
    m, last = data["manifest"], {}
    for s in sorted(data["spans"], key=lambda s: (s["market"], s["start_ns"])):
        if s["start_ns"] < max(m["start_ns"], last.get(s["market"], 0)) or s["end_ns"] > m["end_ns"]:
            _fail("replay.spans", f"{s['market']} 的区间重叠或超出回放时段")
        last[s["market"]] = s["end_ns"]


def _agrees(order, filled: int) -> bool:
    """订单的状态、未成交原因、入账成交与账本终态是否相容。账本记拒收时，只有订单管理可以另给本方原因。"""
    state, why, end, qty = order["state"], order["unfilled_reason"], order["closure"], order["qty_e2"]
    if state not in ENDS:  # 账本已记终态而仍未了结：撤单未确认、成交未到齐、终态未对齐；其余状态不可能
        possible = filled < end["filled_e2"] if state == "closing" else filled <= end["filled_e2"]
        return state in ("cancel_pending", "closing", "disputed") and possible and all(n <= qty for n in (end["filled_e2"], *(c["filled_e2"] for c in end["claims"])))
    if end["reason"] not in ENDS[state] or end["filled_e2"] != filled:
        return False
    if state == "filled":
        return filled == qty and why is None
    if state == "rejected":
        return filled == 0 and why is not None and (why == end["reason"] or order["unfilled_reason_source"] == "order_management")
    return why == end["reason"] and (filled == 0 if why == "fok_unfilled" else filled < qty)


def _overfilled(order, filled: int, current: bool) -> bool:
    """已了结订单的成交是否多到与状态或原因矛盾，不依赖 `closure`。`qty_e2` 是批准量，见 docs。

    旧版没有注明来源的只标未核实，不拒绝。
    """
    checked, why = order["unfilled_reason_source"] == "venue_report", order["unfilled_reason"]
    if (checked or current) and (order["state"] == "rejected" or why in ("rejected", "fok_unfilled")):
        return filled > 0
    return checked and order["state"] == "canceled" and filled >= order["qty_e2"]


def _check_account(data):
    if data["market_environment"] is not None and data["market_environment"] not in MARKETS[data["environment"]]:
        _fail("account.market_environment", f"{data['market_environment']} 行情不能配 {data['environment']} 账户")
    orders, settled = {o["order_id"]: o for o in data["orders"]}, {s["settlement_id"]: s for s in data["settlements"]}
    filled = {}
    for f in data["fills"]:
        o = orders.get(f["order_id"])
        if o is None or (o["market"], o["side"]) != (f["market"], f["side"]):
            _fail("account.fills", f"{f['fill_id']} 找不到市场与方向相同的订单")
        if o["grade"] is None:
            _fail("account.fills", f"{f['fill_id']} 所属订单没有证据等级")
        if (f["yes_price_e4"] - f["level_yes_price_e4"]) * (1 if f["side"] == "yes" else -1) < 0:
            _fail("account.fills", f"{f['fill_id']} 的成交价优于公开价位")
        if f["rebate_e6"] > f["trade_fee_e6"] + f["rounding_e6"]:
            _fail("account.fills", f"{f['fill_id']} 的返还使净费为负")
        filled[f["order_id"]] = filled.get(f["order_id"], 0) + f["qty_e2"]
    for k, q in filled.items():
        if q > orders[k]["qty_e2"]:
            _fail("account.fills", f"订单 {k} 的成交量超过委托量")
    for k, o in orders.items():
        if o["unfilled_reason_source"] and not o["unfilled_reason"]:
            _fail("account.orders", f"订单 {k} 有原因来源而没有原因")
        if o["state"] == "disputed" and not (o["closure"] and o["closure"]["claims"]):
            _fail("account.orders", f"订单 {k} 终态未对齐，却没有列出双方的说法")
        if o["closure"] and not _agrees(o, filled.get(k, 0)):
            _fail("account.orders", f"订单 {k} 的状态、原因或成交量与账本终态矛盾")
        if o["unfilled_reason_source"] == "venue_report" and o["state"] in ENDS and o["unfilled_reason"] not in ENDS[o["state"]]:
            _fail("account.orders", f"订单 {k} 的状态与回报给出的原因矛盾")
        if o["state"] in ENDS and _overfilled(o, filled.get(k, 0), data["converted_from"] in (None, V3)):
            _fail("account.orders", f"订单 {k} 的状态或原因与已入账的成交矛盾")
        if o["unfilled_model_e2"] > o["qty_e2"] - filled.get(k, 0):
            _fail("account.orders", f"订单 {k} 因假设未成交的量超过未成交总量")
    pairs = [(r["scenario"], r["grade"]) for r in data["scenario_results"]]
    if len(pairs) != len(set(pairs)):
        _fail("account.scenario_results", "同一情景与等级重复")
    heads, targets = {}, set()
    for s in data["settlements"]:
        if s["supersedes"] is None:
            if heads.setdefault(s["market"], s) is not s:
                _fail("account.settlements", f"{s['market']} 有两份互不取代的结算")
        elif s["supersedes"] in targets or (old := settled.get(s["supersedes"])) is None or old["market"] != s["market"] or old["announced_at_ns"] > s["announced_at_ns"]:  # 更正可能沿用原公布时刻
            _fail("account.settlements", f"{s['settlement_id']} 的更正链不成立")
        else:
            targets.add(s["supersedes"])
    following = {s["supersedes"]: k for k, s in settled.items() if s["supersedes"]}
    reached = set(ids := [s["settlement_id"] for s in heads.values()])
    while ids := [following[k] for k in ids if k in following]:
        reached |= set(ids)
    if reached != settled.keys():
        _fail("account.settlements", f"{sorted(settled.keys() - reached)} 的更正链没有起点")
    for q in (q for o in data["orders"] for q in (o["decision_quote"], o["arrival_quote"]) if q):
        if q["yes_bid_e4"] >= q["yes_ask_e4"]:
            _fail("account.orders", "报价交叉或锁定，不能作归因基准")
    for r in data["positions"]:
        if r["value_low_e6"] > r["value_high_e6"]:
            _fail("account.positions", "估值下界高于上界")
    for r in data["equity"]:
        if r["equity_low_e6"] > r["equity_high_e6"]:
            _fail("account.equity", "权益下界高于上界")


def check_quality(build: dict) -> dict:
    """采集页的输入：kqr.build 的完整输出。先核对摘要，被改动过的报告不展示。"""
    try:
        body = {k: v for k, v in build.items() if k != "build_sha256"}
        quality = {k: v for k, v in build["quality"].items() if k != "report_sha256"}
        if digest(body) != build["build_sha256"] or digest(quality) != build["quality"]["report_sha256"]:
            raise InputRejected("质量报告与其摘要不符")
    except (KeyError, TypeError, AttributeError) as e:
        raise InputRejected(f"不是 kqr.build 的输出: {type(e).__name__}: {e}") from None
    return build
