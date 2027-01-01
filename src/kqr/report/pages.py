"""四页看板。每页只由各自的输入生成，缺输入就写没有输入，不显示零。"""

from decimal import Decimal

from kqr.report import alerts as al
from kqr.report.attribution import attribute
from kqr.report.html import SEVERITY, Book, diverging, document, e, equity, hours, legend, percent, reliability, scaled, section, strip, table, usd, when
from kqr.report.inputs import ALERT_KINDS, GRADES, REASON_SOURCES, SCENARIOS, V1

STATE = {"valid": ("有效", "good"), "gap": ("缺口", "critical"), "resync": ("等待快照", "warning"), "maintenance": ("维护", "ink2"), "not_open": ("未开盘", "track")}
ITEM_NAMES = {
    "settlement": "到期支付差额", "early_exit": "提前退出", "spread": "点差", "latency": "延迟", "slippage": "深度滑点", "stress": "压力假设",
    "no_benchmark": "无基准价差", "fees": "费用", "adjustment": "账本调整", "residual": "残差",
}  # fmt: skip
GRADE_NAMES = {"C": "C 级", "B": "B 级", "A": "A 级", "unusable": "不可用"}
GRADE_USE = {"C": "可复现的撮合估计", "B": "只能报情景区间", "A": "不能支持成交与收益", "unusable": "不能支持任何结论"}
SCENARIO_NAMES = {"base": "基准", "latency_x2": "延迟加倍", "visible_size_half": "可见量减半", "worse_one_tick": "恶化一档", "joint": "联合压力"}
STAGES = {"decision": "决策", "abstained": "放弃", "intent": "意图", "approved": "批准", "reduced": "缩量", "rejected": "拒绝", "filled": "全部成交", "partially_filled": "部分成交", "unfilled": "未成交"}
ORDER_NAMES = {"pending": "待送达", "open": "挂单", "partially_filled": "部分成交", "cancel_pending": "撤单未确认", "closing": "已终结，成交未到齐", "disputed": "终态未对齐，待人工更正", "unknown": "未知"}
ENDED_NAMES = {"filled": "全部成交", "canceled": "撤销、过期或余量作废", "rejected": "拒绝或未下成"}
ROLES = {"baseline": "基准", "candidate": "候选"}
VERDICTS = {"meets_criteria": "达到预登记标准", "not_rejected": "未被否决", "rejected": "否决", "insufficient_evidence": "证据不足", "not_met": "未达标准"}
SPLITS = {"train": "训练", "validation": "验证", "test": "测试", "blind": "盲测"}
TARGET_PPM = 990_000


def _alerts(book: Book, items: list[dict]) -> str:
    rank = {"critical": 0, "serious": 1, "warning": 2}
    rows = []
    for a in sorted(items, key=lambda a: (rank[a["severity"]], a["start_ns"], a["kind"], a["markets"])):
        name, icon = SEVERITY[a["severity"]]
        shown = "、".join(a["markets"][:6]) + (f" 等 {len(a['markets'])} 个" if len(a["markets"]) > 6 else "")
        recovery = "未恢复或无恢复证据" if a["recovery"] is None else a["recovery"]
        rows.append([
            f'<span class="sev"><span style="color:var(--{a["severity"]})">{icon}</span> {name}</span>', e(ALERT_KINDS[a["kind"]]), f'<span title="{e("、".join(a["markets"]))}">{e(shown or "全局")}</span>',
            when(a["start_ns"]), when(a["end_ns"]) if a["end_ns"] is not None else "未结束", e(a["effect"]),
            book.link(a["recovery_ref"], recovery) if a.get("recovery_ref") else e(recovery), book.link(a["ref"], "查看"),
        ])  # fmt: skip
    return section(f"告警（{len(items)}）", table(["级别", "类型", "影响市场", "开始", "结束", "降级结果", "恢复证据", "证据"], rows))


def _sources(book: Book, data: dict) -> None:
    for x in data["evidence"]:
        book.record("evidence", x["evidence_id"], f"证据 {x['evidence_id']}", x)


def _reason(reason, source) -> str:
    return "—" if reason is None else e(f"{reason}（{REASON_SOURCES[source] if source else '来源未注明'}）")


def _claims(book: Book, order: dict) -> str:
    """未了结订单的原因。终态未对齐时两边的说法与依据都列出。"""
    if order["state"] != "disputed":
        return _reason(order["unfilled_reason"], order["unfilled_reason_source"])
    c = order["closure"]
    said = [f"对方 {book.link(('evidence', x['evidence_id']), x['reason'] or '未给原因')}（成交 {scaled(x['filled_e2'], 2)}）" for x in c["claims"]]
    return "；".join([f"账本 {book.link(('evidence', c['evidence_id']), c['reason'])}（成交 {scaled(c['filled_e2'], 2)}）", *said])


def _ended(book: Book, orders: list[dict]) -> str:
    groups: dict[tuple, list] = {}
    for o in orders:
        if o["state"] in ENDED_NAMES:
            groups.setdefault((o["state"], o["closure"] and o["closure"]["reason"], o["unfilled_reason"], o["unfilled_reason_source"]), []).append(("order", o["order_id"]))
    if not groups:
        return ""
    rows = [[ENDED_NAMES[state], e(held or "—"), _reason(why, source), book.metric(f"已了结订单 {n}", f"{len(refs):,}", "终态、账本终态、原因与来源都相同的订单数", refs)] for n, ((state, held, why, source), refs) in enumerate(sorted(groups.items(), key=lambda x: tuple(v or "" for v in x[0])), 1)]
    return section("已了结订单", table(["状态", "账本终态", "原因", "订单数"], rows, (3,)), note="账本终态是账本当前采用的原因，含人工更正；没有接订单管理时为空。从未发出或认定未下成的订单，账本也记 rejected，看原因一列区分。")


def _run(data: dict) -> str:
    if (source := data["source"]) is None:
        return f"运行 {data['run_id']}"
    older = f"；该文件自称更早由 {data['converted_from']} 转来，未核对" if data["converted_from"] != source["schema_version"] else ""
    return f"运行 {data['run_id']}（由 {source['schema_version']} 转换，原件摘要 {source['sha256'][:12]}{older}）"


def _finish(book: Book, title: str, environment, subtitle, body: str, market="same") -> dict[str, str]:
    # 证据页也核对本页全部链接，断链即失败
    return {f"{book.page}.html": document(book.page, title, environment, body, subtitle, market), f"evidence-{book.page}.html": document(book.page, f"{title}：证据", environment, book.evidence(), subtitle, market)}


def empty(page: str, title: str) -> dict[str, str]:
    return {f"{page}.html": document(page, title, None, section("没有输入", note="本次生成没有提供这一页的输入。没有输入不等于没有问题。"))}


def collection(build: dict, environment: str) -> dict[str, str]:
    title, book, q = "采集完整性", Book("index"), build["quality"]
    start, end, total = q["start_ns"], q["end_ns"], q["total"]
    book.record("build", "summary", "质量报告摘要", {k: build[k] for k in ("build_sha256", "evidence_sha256", "tables_sha256", "counts") if k in build} | {"report_sha256": q["report_sha256"], "start_ns": start, "end_ns": end, "total": total})
    book.record("build", "segments", "原始段清单", {"segments": build["segments"]}, [("build", "summary")])
    for key, name in (("damaged", "损坏段"), ("rejected_records", "被隔离的记录"), ("external", "外部数据覆盖"), ("catalog_runs", "目录采集")):
        book.record("build", key, name, build[key], [("build", "segments")])
    for key, name in (("snapshot_differences", "快照差异"), ("late_connections", "迟到连接"), ("explained_closes", "已解释的收盘"), ("explained_resumptions", "已解释的恢复")):
        book.record("build", key, name, q[key], [("build", "segments")])
    if "plan" in build:
        book.record("build", "plan", "计划来源", build["plan"], [("build", "summary")])

    rows, below = [], []
    for m, r in sorted(q["markets"].items(), key=lambda x: (x[1]["coverage_ppm"] is None, x[1]["coverage_ppm"], x[0])):
        book.record("market", m, m, {k: v for k, v in r.items()}, [("build", "segments")])
        ppm = r["coverage_ppm"]
        if ppm is not None and ppm < TARGET_PPM:
            below.append(m)
        spans = [(s["start_ns"], s["end_ns"], STATE[s["state"]][1], f"{STATE[s['state']][0]} {s['cause'] or ''} {when(s['start_ns'])} 至 {when(s['end_ns'])}") for s in r["intervals"] if s["state"] != "not_open"]
        cover = book.metric(f"覆盖率 {m}", percent(ppm), "有效 ÷（有效 + 缺口 + 等待快照），向下取整", [("market", m)])
        rows.append([book.link(("market", m), m), strip(spans, start, end), cover, hours(r["expected_ns"]), hours(r["time_ns"]["gap"] + r["time_ns"]["resync"]), e("、".join(r["lost_ns"]) or "—")])
    each = [("market", m) for m in q["markets"]] or [("build", "summary")]
    tiles = [
        book.tile("总覆盖率", percent(total["coverage_ppm"]), "全部计划市场的有效时长 ÷ 应有时长，坏区间留在分母", each, "目标不低于 99%"),
        book.tile("未知缺口", hours(total["unknown_gap_ns"]), "原因不在已知清单中的失效时长", each, "目标为零"),
        book.tile("应有时长", hours(total["expected_ns"]), "有效 + 缺口 + 等待快照，各市场相加", each, f"{len(q['markets'])} 个计划市场"),
        book.tile("低于 99% 的市场", str(len(below)), "覆盖率低于 990000 ppm 的计划市场数", [("market", m) for m in below] or each),
        book.tile("损坏段", str(len(build["damaged"])), "整段移出、不参与重建的原始段数", [("build", "damaged")]),
        book.tile("公开逐笔", f"{build['counts']['trades']:,}", "按 trade_id 归并后的成交笔数", [("build", "summary")], f"冲突 {build['counts']['trade_conflicts']}"),
    ]
    head = ["市场", "时间条", "覆盖率", "应有时长", "失效时长", "失效原因"]
    causes = [[e(k), book.metric(f"失效时长 {k}", hours(v), "该原因的失效时长，各市场相加", [("market", m) for m, r in q["markets"].items() if k in r["lost_ns"]])] for k, v in sorted(total["lost_ns"].items(), key=lambda x: -x[1])]
    checks = []
    for m, r in sorted(q["markets"].items()):
        stream, rest = r["snapshot_checks"]["stream"], r["snapshot_checks"]["rest"]
        if any(stream.values()) or any(rest.values()):
            checks.append([book.link(("market", m), m), *(str(stream[k]) for k in ("requested", "agreed", "differed")), *(str(rest[k]) for k in ("agreed", "differed", "incomparable"))])
    x, external = build["external"], []
    for b in x.get("batches", []):
        external.append(["预报批次", e("/".join(map(str, b["batch"]))), e(b["status"]), f"可见时刻 {when(b['available_at_ns'])}"])
    for o in x.get("observations", []):
        external.append(["站点观测", e(o["station"]), f"{o['timely']}/{o['slots']}", f"其中有温度 {o['with_temperature']}"])
    for c in x.get("climate", []):
        external.append(["气候日报", e(c["location"]), f"{c['usable']}/{c['slots']}", f"产品 {len(c['products'])}，正文齐 {sum(p['status'] == 'received' for p in c['products'])}"])
    few = 40
    body = f'<div class="tiles">{"".join(tiles)}</div>' + _alerts(book, al.from_quality(build))
    more = f"<details><summary>其余 {len(rows) - few} 个市场，覆盖率均不低于上表</summary>{table(head, rows[few:], (2, 3, 4))}</details>" if len(rows) > few else ""
    body += section("各市场时间条", legend([(n, c) for n, c in STATE.values()]), table(head, rows[:few], (2, 3, 4)), more, note="按覆盖率从低到高。不足两个像素的区间放大到可见，时长以右侧数字为准。")
    body += section("失效原因", table(["原因", "时长"], causes, (1,)))
    body += section("快照核对", table(["市场", "流内请求", "一致", "不一致", "抽检一致", "不一致", "不可比"], checks, range(1, 7)))
    body += section("外部数据", table(["类别", "对象", "合格/应有", "说明"], external) if x["configured"] else '<p class="note">本次计划没有要求天气数据。</p>', "<p>" + book.link(("build", "external"), "查看外部数据证据") + "</p>")
    return _finish(book, title, environment, f"{when(start)} 至 {when(end)}，报告 {build['build_sha256'][:12]}", body)


def replay(data: dict) -> dict[str, str]:
    title, book, m = "回放质量", Book("replay"), data["manifest"]
    _sources(book, data)
    book.record("manifest", "run", "运行清单", m, [("evidence", m["evidence_id"])])
    grades, markets = {"unusable": "serious", "A": "g1", "B": "g2", "C": "g3"}, {}
    for s in data["spans"]:
        markets.setdefault(s["market"], []).append(s)
    rows, sums = [], dict.fromkeys(("A", "B", "C", "lost"), 0)
    for name, spans in sorted(markets.items()):
        book.record("spans", name, f"{name} 的证据区间", spans, [("evidence", x) for x in dict.fromkeys(s["evidence_id"] for s in spans)])
        t = dict.fromkeys(sums, 0)
        for s in spans:
            k = "lost" if s["state"] in al.LOST or s["state"] == "valid" and s["grade"] == "unusable" else s["grade"] if s["state"] == "valid" else None
            if k:
                t[k] += s["end_ns"] - s["start_ns"]
        for k in sums:
            sums[k] += t[k]
        marks = [(s["start_ns"], s["end_ns"], grades[s["grade"]] if s["state"] == "valid" else STATE[s["state"]][1], f"{GRADE_NAMES[s['grade']]} {STATE[s['state']][0]} {when(s['start_ns'])} 至 {when(s['end_ns'])}") for s in spans if s["state"] != "not_open"]
        rows.append([book.link(("spans", name), name), strip(marks, m["start_ns"], m["end_ns"], 420), *(hours(t[k]) for k in sums)])
    every, whole = [("spans", k) for k in markets] or [("manifest", "run")], sum(sums.values())
    tiles = [book.tile(f"{g} 级有效占比" if g != "lost" else "失效占比", percent(sums[g] * 1_000_000 // whole if whole else None), "该档时长 ÷（三档有效 + 失效），失效含盘口失效与输入不足，留在分母", every, note) for g, note in (("C", "可复现的撮合估计"), ("B", "只报情景区间"), ("A", "只报概率表现"), ("lost", "期间不成交"))]
    failed = [c for c in data["checks"] if c["status"] == "fail"]
    tiles.append(book.tile("未通过的检查", str(len(failed)), "状态为 fail 的可复现检查数", [("evidence", c["evidence_id"]) for c in data["checks"]] or [("manifest", "run")], f"未运行 {sum(c['status'] == 'not_run' for c in data['checks'])}"))
    funnel = [[e(STAGES[f["stage"]]), _reason(f["reason"], f["reason_source"]) if f["reason_source"] or data["converted_from"] == V1 and f["stage"] in ("partially_filled", "unfilled") else e(f["reason"] or "—"), book.metric(f"漏斗 {i + 1} {STAGES[f['stage']]} {f['reason'] or ''}".strip(), f"{f['count']:,}", "回放输出的计数", [("evidence", f["evidence_id"])])] for i, f in enumerate(data["funnel"])]
    status = {"pass": ("good", "通过"), "fail": ("critical", "未通过"), "not_run": ("warning", "未运行")}
    checks = [[e(c["name"]), f'<span style="color:var(--{status[c["status"]][0]})">{SEVERITY[status[c["status"]][0]][1]}</span> {status[c["status"]][1]}', e(c["detail"]), book.link(("evidence", c["evidence_id"]), "查看")] for c in data["checks"]]
    body = f'<div class="tiles">{"".join(tiles)}</div>' + _alerts(book, al.declared(data) + al.from_replay(data))
    body += section("证据等级", legend([("A 级", "g1"), ("B 级", "g2"), ("C 级", "g3"), ("输入不足", "serious"), ("缺口", "critical"), ("等待快照", "warning"), ("维护", "ink2"), ("未开盘", "track")]), table(["市场", "时间条", "A 级", "B 级", "C 级", "失效"], rows, (2, 3, 4, 5)), note="各档分列，不合并成一个收益数字。")
    body += section("从决策到成交", table(["阶段", "原因", "数量"], funnel, (2,)))
    body += section("可复现检查", table(["检查", "结果", "说明", "证据"], checks))
    body += section("排除的市场", table(["市场", "原因", "证据"], [[e(x["market"]), e(x["reason"]), book.link(("evidence", x["evidence_id"]), "查看")] for x in data["excluded"]]))
    body += section("运行清单", table(["项", "值"], [[e(k), e(when(v) if k.endswith("_ns") else v)] for k, v in m.items()]))
    return _finish(book, title, data["environment"], _run(data), body)


def model(data: dict) -> dict[str, str]:
    title, book = "模型校准", Book("model")
    _sources(book, data)
    rows, strata, charts, versus, skipped, blind = [], [], [], [], [], []
    for i, v in enumerate(data["evaluations"], 1):
        name, key = f"{v['model']} {v['version']}", f"{i}"
        label = f"{v['series']} {name} {SPLITS[v['split']]}"
        book.record("evaluation", key, f"评估 {i}：{label}", v, [("evidence", x) for x in dict.fromkeys([v["evidence_id"], *(s["evidence_id"] for s in v["strata"] + v["reliability"])])])
        src = [("evaluation", key)]
        if v["split"] == "blind":
            blind.append([e(v["series"]), e(name), book.metric(f"盲测结论 {i} {label}", VERDICTS.get(v["verdict"], v["verdict"]), "按预登记条件判定，数字封存", src), str(v["attempts"])])
            continue
        interval = f"{v['brier_low']} 至 {v['brier_high']}" if v["brier_low"] is not None and v["brier_high"] is not None else "—"
        if interval != "—":
            interval += f"（单侧水平 {v['alpha']} ÷ {v['corrected_for']}）"
        skipped += [[e(label), e(x["reason"]), str(x["count"])] for x in v["skipped"]]
        if c := v["comparison"]:
            band = f"{c['low']} 至 {c['high']}" if c["low"] is not None and c["high"] is not None else "—"
            versus.append([e(label), e(c["baseline"]), book.metric(f"Brier 差 {i} {label}", c["brier_diff"], "模型减基准，只在双方都打分的决策上比较，负值表示模型更好", src), e(band), str(c["n"]), str(c["only_model"]), str(c["only_baseline"])])
        rows.append([
            e(v["series"]), e(name) + ("<br>探索性" if v["exploratory"] else ""), ROLES[v["role"]], SPLITS[v["split"]], str(v["n"]), e(v["coverage"]), str(v["groups"]), e(v["effective"] or "—"), book.metric(f"Brier {i} {label}", v["brier"] or "—", "评估线程给出的 Brier 分数，越低越好", src), e(interval),
            book.metric(f"对数损失 {i} {label}", v["log_loss"] or "—", "评估线程给出的对数损失，越低越好", src), str(v["attempts"]),
        ])  # fmt: skip
        strata += [[e(label), e(s["name"]), str(s["n"]), str(s["groups"]), e(s["brier"] or "—"), e(s["log_loss"] or "—"), book.link(("evidence", s["evidence_id"]), "查看")] for s in v["strata"]]
        full = [b for b in v["reliability"] if b["n"] and b["mean_predicted"] is not None and b["observed"] is not None]
        if full:
            dots = [(float(Decimal(b["mean_predicted"])), float(Decimal(b["observed"])), b["n"], f"预测 {b['mean_predicted']}，实际 {b['observed']}，样本 {b['n']}") for b in full]
            bins = table(["分箱", "样本", "平均预测", "实际频率"], [[e(f"{b['low']}–{b['high']}"), str(b["n"]), e(b["mean_predicted"] or "—"), e(b["observed"] or "—")] for b in v["reliability"]], (1, 2, 3))
            charts.append(f'<div class="tile"><span>{book.link(("evaluation", key), label)}</span>{reliability(dots)}<details><summary>分箱数据</summary>{bins}</details></div>')
    body = _alerts(book, al.declared(data))
    body += section("各模型分数", table(["系列", "模型", "角色", "切分", "打分样本", "覆盖率", "分组", "有效样本", "Brier", "Brier 区间", "对数损失", "尝试次数"], rows, (4, 5, 6, 7, 8, 9, 10, 11)), note="只列评估结果，不据此判断能否盈利。训练集分数不作结论。覆盖率低时，分数只代表模型愿意回答的部分。标“探索性”的用了未证实可见性的输入，不能认证。")
    body += section("与基准比较", table(["评估", "基准", "Brier 差", "区间", "共同样本", "仅模型", "仅基准"], versus, (2, 3, 4, 5, 6)), note="模型减基准，负值表示模型更好。区间跨零即不能说明有差别。")
    body += section("盲测", table(["系列", "模型", "结论", "尝试次数"], blind, (3,)), note="只公布结论，数字封存。")
    body += section("未打分的样本", table(["评估", "原因", "数量"], skipped, (2,)))
    body += section("可靠性曲线", f'<div class="tiles" style="grid-template-columns:repeat(auto-fit,minmax(270px,1fr))">{"".join(charts)}</div>' if charts else '<p class="note">没有分箱数据。</p>', note="横轴为平均预测概率，纵轴为实际频率，虚线为完全校准。")
    body += section("分层", table(["评估", "层", "样本", "分组", "Brier", "对数损失", "证据"], strata, (2, 3, 4, 5)))
    return _finish(book, title, data["environment"], _run(data), body)


def account(data: dict) -> dict[str, str]:
    title, book, a = "资金与异常", Book("account"), attribute(data)
    _sources(book, data)
    for kind, rows, key, name in (("order", "orders", "order_id", "订单"), ("fill", "fills", "fill_id", "成交"), ("settlement", "settlements", "settlement_id", "结算"), ("position", "positions", "market", "持仓"), ("equity", "equity", "at_ns", "权益")):
        for r in data[rows]:
            refs = [r["evidence_id"], *(r[k]["evidence_id"] for k in ("decision_quote", "arrival_quote") if r.get(k))]
            book.record(kind, str(r[key]), f"{name} {r[key]}", r, [("evidence", x) for x in dict.fromkeys(refs)] + ([("order", r["order_id"])] if kind == "fill" else []))
    known = {**{f["fill_id"]: "fill" for f in data["fills"]}, **{s["settlement_id"]: "settlement" for s in data["settlements"]}}
    for x in data["entries"]:
        book.record("entry", x["entry_id"], f"分录 {x['entry_id']}", x, [("evidence", x["evidence_id"])] + ([(known[x["cause_id"]], x["cause_id"])] if x["cause_id"] in known else []))

    pieces = [(i, p, {**p["half"]}) for i, p in enumerate(a["pieces"], 1)]
    for i, p, half in pieces:
        shown = {k: v for k, v in p.items() if k != "half"} | {ITEM_NAMES[k] + "（美元）": usd(v) for k, v in half.items()}
        book.record("piece", str(i), f"归因批次 {i}（{p['market']}）", shown, [("fill", f) for f in p["fill_ids"]] + ([("settlement", p["settlement_id"])] if p["settlement_id"] else []))
    touching = lambda *names: [("entry", x["entry_id"]) for x in data["entries"] if any(leg["account"] in names for leg in x["legs"])]  # noqa: E731
    everything = [("entry", x["entry_id"]) for x in data["entries"]]
    if not everything:
        return _finish(book, title, data["environment"], _run(data), _alerts(book, al.declared(data) + al.from_account(data, a)) + section("没有分录", note="账本为空，不计算任何资金指标。"), data["market_environment"])

    def sources(item, market=None):
        if item == "fees":
            return [("fill", f["fill_id"]) for f in data["fills"] if market in (None, f["market"])] + [("entry", x["entry_id"]) for x in data["entries"] if x["cause_type"] == "settlement" and any(leg["account"] == "fees" for leg in x["legs"])]
        if item == "adjustment":
            return touching("adjustment")
        if item == "residual":
            return touching("realized_pnl", "fees", "adjustment")
        return [("piece", str(i)) for i, p, half in pieces if item in half and market in (None, p["market"])]

    total = a["total"]
    values = {**total["items_half"], "residual": total["residual_half"]}
    bars, items = [], []
    for k, v in values.items():
        if k in ("no_benchmark", "adjustment", "stress") and not v and not sources(k):
            continue
        bars.append((ITEM_NAMES[k], v, usd(v)))
        items.append([ITEM_NAMES[k], book.metric(f"归因 {ITEM_NAMES[k]}", usd(v), "见 docs/report-input.md 的归因表；各批次相加", sources(k) or everything)])
    items.append(["<b>净损益</b>", book.metric("净损益（账本）", usd(total["net_half"]), "realized_pnl 与 adjustment 贷方净额 − fees 借方净额，只取自分录", touching("realized_pnl", "fees", "adjustment") or everything)])

    last = max(data["equity"], key=lambda r: r["at_ns"]) if data["equity"] else None
    failed = [c for c in a["checks"] if c["status"] == "fail"]
    held_grades = [g for g in reversed(GRADES) if g in a["grades"]]
    if failed:
        note = "对账未通过，此数不可采用"
    elif a["maker_unmodeled"]:
        note = "含未建模的挂单成交，不可认证"
    elif data["certification_issues"]:
        note = f"有 {len(data['certification_issues'])} 项未满足认证条件，不作收益结论"
    elif held_grades != ["C"] and held_grades:
        note = "、".join(GRADE_NAMES[g] for g in held_grades) + "，不作单一收益结论"
    else:
        note = "对账通过；不含未平仓"
    tiles = [
        f'<div class="tile"><span>已实现净损益（美元）</span><b>{book.link(("metric", "净损益（账本）"), usd(total["net_half"]))}</b><span>{note}</span></div>',
        book.tile("总现金（美元）", scaled(a["ledger_cash_e6"], 6), "cash_available + cash_reserved 的借方余额", touching("cash_available", "cash_reserved") or everything),
        book.tile("归因残差（美元）", usd(total["residual_half"]), "账本净损益 − 各归因项之和", touching("realized_pnl", "fees", "adjustment") or everything, "须为零"),
        book.tile("资金占用（美元·小时）", scaled(a["capital_e6_ns"] // (3600 * 10**9), 6), "（预留 + 持仓成本）对时间积分，不计入净损益", touching("cash_reserved", "position_cost") or everything, f"峰值 {scaled(a['capital_peak_e6'], 6)} 美元"),
        book.tile("对账未通过", str(len(failed)), "未通过的对账项数", list(dict.fromkeys(r for c in failed for r in c["refs"])) or everything, f"共 {len(a['checks'])} 项"),
    ]
    if last:
        tiles.insert(1, book.tile("权益（美元）", f"{scaled(last['equity_low_e6'], 6)} 至 {scaled(last['equity_high_e6'], 6)}" if last["equity_low_e6"] != last["equity_high_e6"] else scaled(last["equity_low_e6"], 6), "总现金 + 持仓可清算价值的上下界", [("equity", str(last["at_ns"]))], when(last["at_ns"])))
    body = f'<div class="tiles">{"".join(tiles)}</div>' + _alerts(book, al.declared(data) + al.from_account(data, a))
    body += section("归因", diverging(bars), table(["项", "美元"], items, (1,)), note="到期与退出从决策时中价起算。点差、延迟、滑点已体现在成交价里，这里只作解释，没有再扣一次。")
    parts = [(name, sum(f[k] for f in data["fills"])) for name, k in (("成交费", "trade_fee_e6"), ("舍入", "rounding_e6"), ("返还", "rebate_e6"))]
    if data["fills"]:
        body += section("费用构成", table(["项", "美元"], [[n, book.metric(f"费用构成 {n}", scaled(v, 6), "各笔成交该项之和；净费用 = 成交费 + 舍入 − 返还", [("fill", f["fill_id"]) for f in data["fills"]])] for n, v in parts], (1,)), note="账本在标量结算时另记的舍入不在此列。")
    body += section("分证据等级", _grades(book, data, a, held_grades), note="市场取其成交中的最低等级。不同等级不合并成一个收益数字。")
    shown = [k for k in (*total["items_half"], "residual") if any({**r["items_half"], "residual": r["residual_half"]}[k] for r in a["markets"].values())]
    by_market = []
    for m, r in sorted(a["markets"].items(), key=lambda x: (x[0] is None, x[0])):
        full, own = {**r["items_half"], "residual": r["residual_half"]}, [("entry", x["entry_id"]) for x in data["entries"] if (known.get(x["cause_id"]) and _market(data, x["cause_id"]) == m) or (m is None and x["cause_id"] not in known)]
        by_market.append([e(m or "未归属市场"), *(usd(full[k]) for k in shown), book.metric(f"净损益 {m or '未归属市场'}", usd(r["net_half"]), "该市场的分录净损益", own)])
    body += section("分市场归因", table(["市场", *(ITEM_NAMES[k] for k in shown), "净损益"], by_market, range(1, len(shown) + 2)))
    live = [[book.link(("order", o["order_id"]), o["order_id"]), e(o["market"]), o["side"].upper(), scaled(o["qty_e2"], 2), ORDER_NAMES[o["state"]], _claims(book, o), when(o["decided_at_ns"])] for o in data["orders"] if o["state"] in ORDER_NAMES]
    body += section("未了结订单", table(["订单", "市场", "方向", "张数", "状态", "原因", "决策时刻"], live, (3,)), note="撤单未确认、成交未到齐、终态未对齐与未知的订单可能仍占用预留，不算撤销，也不算未成交机会。")
    body += _ended(book, data["orders"])
    missed = []
    for o in a["opportunities"]:
        src = [("order", o["order_id"])] + ([("settlement", o["settlement_id"])] if o["settlement_id"] else [])
        value = book.metric(f"未成交机会 {o['order_id']}", usd(o["half"]) if o["half"] is not None else "未知", "（结算值 − 决策时对侧价）× 未成交量，未扣费用，不计入净损益", src)
        missed.append([book.link(("order", o["order_id"]), o["order_id"]), e(o["market"]), scaled(o["unfilled_e2"], 2), scaled(o["model_e2"], 2), _reason(o["reason"], o["reason_source"]), value, e(o["unknown"] or "")])
    body += section("未成交机会", table(["订单", "市场", "未成交张数", "其中因假设", "原因", "若按决策时报价成交（美元）", "说明"], missed, (2, 3, 5)), note="备查，不计入净损益，也未扣除费用。“因假设”指被深度折扣、参与率或此前消耗挡住，公开盘口上本来有量。")
    held = [[book.link(("position", p["market"]), p["market"]), p["side"].upper(), scaled(p["qty_e2"], 2), scaled(p["cost_e6"], 6), scaled(p["value_low_e6"], 6), scaled(p["value_high_e6"], 6), when(p["at_ns"])] for p in data["positions"]]
    body += section("未平仓", table(["市场", "方向", "张数", "成本", "可清算下界", "可清算上界", "估值时刻"], held, (2, 3, 4, 5)), note="用对侧可执行深度估值，不用中价。缺报价时上下界拉开。")
    if data["equity"]:
        ordered = sorted(data["equity"], key=lambda r: r["at_ns"])
        series = [(r["at_ns"], r["cash_available_e6"] + r["cash_reserved_e6"], r["equity_low_e6"], r["equity_high_e6"]) for r in ordered]
        listing = table(["时刻", "可用现金", "预留", "权益下界", "权益上界"], [[book.link(("equity", str(r["at_ns"])), when(r["at_ns"])), *(scaled(r[k], 6) for k in ("cash_available_e6", "cash_reserved_e6", "equity_low_e6", "equity_high_e6"))] for r in ordered], (1, 2, 3, 4))
        body += section("权益与现金", equity(series), f"<details><summary>数据表</summary>{listing}</details>")
    body += section("认证条件", table(["未满足的条件"], [[e(x)] for x in data["certification_issues"]]) if data["certification_issues"] else '<p class="note">账本没有列出未满足的条件。</p>', note="由账本给出，例如账户舍入精度未核实、费率仅为情景、订单没有终态。")
    mark = {"pass": ("good", "通过"), "fail": ("critical", "未通过")}
    body += section("对账", table(["检查", "结果", "说明"], [[e(c["name"]), f'<span style="color:var(--{mark[c["status"]][0]})">{SEVERITY[mark[c["status"]][0]][1]}</span> {mark[c["status"]][1]}', e(c["detail"])] for c in a["checks"]]))
    return _finish(book, title, data["environment"], _run(data), body, data["market_environment"])


def _grades(book: Book, data: dict, a: dict, held: list[str]) -> str:
    """B 级只给区间，且五个标准情景缺一不可，避免只挑好看的。"""
    results = {}
    for r in data["scenario_results"]:
        results.setdefault(r["grade"], {})[r["scenario"]] = r
    rows = []
    for g in [g for g in reversed(GRADES) if g in held or g in results]:
        mine = [("entry", x["entry_id"]) for x in data["entries"] if a["grade_of"].get(_market(data, x["cause_id"])) == g]
        here = book.metric(f"净损益 {GRADE_NAMES[g]}", usd(a["grades"][g]), "该等级各市场的分录净损益之和", mine) if g in held else "—"
        got = results.get(g, {})
        lacking = [SCENARIO_NAMES[s] for s in SCENARIOS if s not in got]
        nets = [r["net_e6"] for r in got.values()]
        band = "缺情景：" + "、".join(lacking) if lacking else book.metric(f"情景区间 {GRADE_NAMES[g]}", f"{scaled(min(nets), 6)} 至 {scaled(max(nets), 6)}", "五个标准情景净损益的最小值与最大值", [("evidence", r["evidence_id"]) for r in got.values()])
        rows.append([GRADE_NAMES[g], GRADE_USE[g], here, band])
    return table(["等级", "用途", f"本次（{SCENARIO_NAMES[data['scenario']]}情景）", "五情景区间"], rows, (2, 3))


def _market(data: dict, cause: str) -> str | None:
    return next((r["market"] for rows, key in (("fills", "fill_id"), ("settlements", "settlement_id")) for r in data[rows] if r[key] == cause), None)
