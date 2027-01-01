"""把一条追溯记录写成可读的文字。只排版，不计算新的结论。"""

from datetime import UTC, datetime


def _t(ns: int | None) -> str:
    return "来源未提供" if ns is None else f"{datetime.fromtimestamp(ns // 10**9, UTC):%Y-%m-%d %H:%M:%S}Z"


def _n(x: float | None, digits: int = 1) -> str:
    return "无" if x is None else f"{x:.{digits}f}"


def _range(b: dict) -> str:
    return f"≤{b['high_f']}" if b["low_f"] is None else f"≥{b['low_f']}" if b["high_f"] is None else f"{b['low_f']}–{b['high_f']}"


def render(u: dict, t: dict) -> str:
    """u、t 为同一样本在 universe 与 traces 中的行。"""
    day, seen, b = t["day"], t["observed"], t["batch"]
    out = [f"# {u['sample_id']}", "", f"- 环境 {u['environment']}，分层 {u['layer']}，预报产品 {u['source']}", f"- 决策时刻 {_t(t['decision_ns'])}"]
    out.append(f"- 气候日 {_t(day['climate_start_ns'])} 至 {_t(day['climate_end_ns'])}；民用日 {_t(day['civil_start_ns'])} 至 {_t(day['civil_end_ns'])}，" + ("两者相同" if day["same"] else "**两者不同**"))
    out += ["", "## 原始预报批次", ""]
    if b is None:
        out.append(f"没有可用批次。原因: {t['missing']}")
    else:
        out += [
            f"- 批次 {b['run_id']}，清单摘要 {b['plan_sha256'][:16]}，可见档位 {b['tier']}",
            f"- 初始化 {_t(b['initialized_at_ns'])}；签发 {_t(b['issued_at_ns'])}；对象最后修改 {_t(b['source_last_modified_ns'])}",
            f"- 回补收到 {_t(b['backfilled_at_ns'])}；假定可用 {_t(b['assumed_from_ns'])}（假定，不是证据）" if b["tier"] == "V3" else f"- 首次收齐 {_t(b['first_complete_ns'])}；核对后可用 {_t(b['usable_from_ns'])}",
            f"- {len(b['inputs'])} 个输入，各自的路径、字节范围、收到时刻与内容摘要在 traces.jsonl；首个为 {b['inputs'][0]['path']} {b['inputs'][0]['byte_range']}，摘要 {b['inputs'][0]['blob_sha256'][:16]}",
        ]
    out += [f"- 更新的批次 {r['run_id']} 已初始化，但决策时只收到 {r['received_inputs']}/{r['expected_inputs']} 个输入，不使用" for r in t["not_readable"]]
    if t["curve"]:
        left = [v for v in t["curve"] if v["remaining"]]
        out += ["", f"## 预报曲线（格点 {', '.join(t['curve'][0]['grid_point'])}，剩余时段）", "", "| 有效时刻 | 时效 h | 原值 | °F |", "|---|---|---|---|"]
        out += [f"| {_t(v['valid_ns'])} | {v['lead_h']} | {v['raw']} {v['unit']} | {_n(v['f'])} |" for v in left]
    out += ["", "## 观测与特征", ""]
    if seen["readings"]:
        out.append(f"- 当天已见 {seen['readings']} 次读数，最高 {seen['high_c']} °C，观测于 {_t(seen['high_at_ns'])}，收到于 {_t(seen['received_at_ns'])}，证据 {seen['evidence']}")
    else:
        out.append("- 气候日内尚无读数")
    out.append(f"- 已达最高的最低可能值 {seen['lowest_possible_high_f'] if seen['lowest_possible_high_f'] is not None else '无'} °F；剩余时段预报最高 {_n(t['remaining_high_f'])} °F；当前误差（读数减预报）{_n(t['current_error_f'])} °F")
    out += [f"- 日报 {r['product_id']}（{'类别认不出' if r['formal'] is None else '正式' if r['formal'] else '初步'}）签发 {_t(r['issued_at_ns'])}，收到 {_t(r['received_at_ns'])}，最高 {'认不出' if r['high_f'] is None else str(r['high_f']) + ' °F'}" for r in t["climate_reports"]]
    out += ["", "## 概率分布", ""]
    done = [p for p in t["predictions"] if p["status"] == "predicted"]
    if done:
        out += ["| 分桶 °F | " + " | ".join(p["model"] for p in done) + " |", "|---" * (len(done) + 1) + "|"]
        out += [f"| {_range(b)} | " + " | ".join(f"{p['buckets'][i]['p']:.4f}" for p in done) + " |" for i, b in enumerate(done[0]["buckets"])]
        for label, key in (("桶间空隙", "p_between_buckets"), ("异常支付", "p_abnormal"), ("合计", "p_total")):
            out.append(f"| {label} | " + " | ".join(f"{p[key]:.4f}" for p in done) + " |")
        out += ["", *(f"- {p['model']}: 拟合时刻 {_t(p['fit_ns'])}，训练记录 {p['training_samples']} 条" for p in done)]
    for p in t["predictions"]:
        if p["status"] == "degrees_only":
            out.append(f"- {p['model']}: 合约不可用（{p['reason']}），只给逐度分布: " + "，".join(f"{d}°F {q:.3f}" for d, q in p["degrees_f"] if q >= 0.005))
        elif p["status"] == "abstained":
            out.append(f"- {p['model']}: 不给概率，原因 {p['reason']}")
    return "\n".join(out) + "\n"
