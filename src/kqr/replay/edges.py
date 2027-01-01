"""同一样本取规则变更的早晚两端各跑一遍后，逐单列出分歧。

两端只是敏感性情景：不从中择优，也不构成收益或成交的严格上下界。一次运行里所有市场取同一端，没有枚举各市场不同端的组合。
这里的不确定性只来自规则何时生效，与同刻次序、成交假设的不确定性分开报告。
"""

from collections.abc import Mapping
from dataclasses import fields

from kqr.ledger.types import Intent
from kqr.replay.engine import ReplayResult
from kqr.replay.provenance import Unverified, _intact, valid_runs

SCHEMA = "edge-comparison/1"
OUTCOME = ("filled_e2", "yes_notional_e6", "end", "ended_at_ns", "released_at_ns")
_EVENTS = ("streams", "events_sha256", "event_count", "stream_order")
_INTENT = {f.name for f in fields(Intent)}


def compare_edges(late: tuple[ReplayResult, Mapping], early: tuple[ReplayResult, Mapping]) -> dict:
    """参数为 `replay_from_books` 的返回值，依次为晚端与早端。两次运行除取哪一端外有任何不同即拒绝。

    differing 列出结果不同的每张委托，两端并列；只有一端送出的，另一端为空。委托按请求号对应。valid_runs 为各端各市场有效的决策段，两端可以不同。
    """
    runs = {"late": late, "early": early}
    for name, (result, record) in runs.items():
        _intact(result, record)
        if not record["rules"] or record["rules"]["edge"] != name:
            raise Unverified("须依次给出规则来源取早晚两端的运行，先晚端后早端")
    (a, x), (b, y) = late, early
    if any(x["rules"][k] != y["rules"][k] for k in ("changes_sha256", "markets")):
        raise Unverified("两端的撮合规则不是同一份合约目录")
    if _sample(a.manifest) != _sample(b.manifest) or any(x[k] != y[k] for k in ("books_sha256", "evidence_sha256", "windows", "coverage", "max_age_ns")):
        raise Unverified("两次运行不是同一样本：除规则取哪一端外，设定与输入须完全相同")
    orders = {name: _orders(result.trace) for name, (result, _) in runs.items()}
    names = sorted(orders["late"].keys() | orders["early"].keys())
    differing = []
    for request in names:
        one, two = (orders[e].get(request) for e in runs)
        if one != two:
            changed = [k for k in OUTCOME if one[k] != two[k]] if one and two else ["sent"]
            differing.append({"request_id": request, "market": (one or two)["market"], "fields": changed or ["arrived_at_ns"], "late": one, "early": two})
    decided = [[(t["reason"], t["intents"]) for t in result.trace if t["type"] == "decision"] for result, _ in runs.values()]
    return {
        "schema": SCHEMA, "changes_sha256": x["rules"]["changes_sha256"],
        **{name: {"replay_manifest_sha256": r["replay_manifest_sha256"], "trace_sha256": r["trace_sha256"], "rules_events_sha256": r["rules"]["events_sha256"],
                  "valid_runs": valid_runs(q, r, r["coverage"])} for name, (q, r) in runs.items()},
        "decisions": len(decided[0]), "decisions_differing": sum(p != q for p, q in zip(*decided, strict=True)),
        "orders": len(names), "differing": differing,
    }  # fmt: skip


def _sample(manifest: Mapping) -> dict:
    """清单中与取哪一端无关的部分。"""
    streams = {k: v for k, v in manifest["streams"].items() if not k.startswith("rules:")}
    return {k: v for k, v in manifest.items() if k not in _EVENTS} | {"streams": streams}


def _orders(trace) -> dict[str, dict]:
    """每张送出的委托的结果。ended 为交易所一侧终结的时刻，released 为本方收到、释放预留的时刻；没有终结的为空。"""
    out = {}
    for t in trace:
        if t["type"] == "gate":
            for s in t["submissions"]:
                if s["body"].keys() == _INTENT:
                    out[s["request_id"]] = {"market": s["entity"][1], "arrived_at_ns": None, "filled_e2": 0, "yes_notional_e6": 0, "end": None, "ended_at_ns": None, "released_at_ns": None}
        elif t["type"] == "arrival" and t["request_id"] in out:
            out[t["request_id"]]["arrived_at_ns"] = t["at_ns"]
        elif t["type"] == "report" and (row := out.get(t["report"]["request_id"])) is not None:
            r = t["report"]
            if r["kind"] == "fill":
                row["filled_e2"] += r["body"]["count_e2"]
                row["yes_notional_e6"] += r["body"]["count_e2"] * r["body"]["yes_price_e4"]
            elif r["kind"] in ("closed", "rejected"):
                row |= {"end": r["body"]["reason"], "ended_at_ns": r["occurred_at_ns"], "released_at_ns": t["at_ns"]}
    return out
