"""核对 event_lifecycle 帧能否作为事件所属系列的证据，在录制机器上离线只读运行。输出只有环境、份数、协议规定的字段名与是否一致，不含代码、价格、时刻或来源的其他字段名，可以转述。

用法：python tools/check_event_frames.py --market-dir <盘口录制> --reference-dir <参考数据录制> --series KXBTC15M --series KXHIGHNY --series KXHIGHCHI
只读已封段的记录，录制中的目录也可用；未封段的部分不计，份数列在 unsealed_segments。

退出码：0 没有损坏段，没有发现帧不可信，且每个指定系列都有帧与目录页相互印证；3 有矛盾、帧不合预期或证据不足；1 输入不可用，或两个目录不属同一环境。通过不等于批准映射。
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.ingest.segments import SegmentReader, StoreFailed  # noqa: E402

NS = 10**9
CHANNEL, EVENT, MARKET = "market_lifecycle_v2", "event_lifecycle", "market_lifecycle_v2"
KINDS = (EVENT, MARKET, "event_fee_update", "event_finalized", "milestone_updated")  # 官方协议中该频道的全部帧，共用一个序号
CONTROL = {"subscribed", "unsubscribed", "ok", "error"}  # 命令的回应，不占序号
REQUIRED = {"event_ticker": str, "series_ticker": str, "exchange_index": int, "title": str, "subtitle": str, "collateral_return_type": str}
OPTIONAL = {"strike_date": int, "strike_period": str}
LAGS = ((0, "page_first"), (60, "within_1min"), (660, "within_11min"), (3600, "within_1h"))  # 参考录制每 600 秒一轮
NOTED = ("sequence_gaps", "repeated_or_backward", "sending_ts_ms_missing", "frames_with_unknown_fields")  # 不影响已收到的帧是否可信，只列出


class Refused(ValueError):
    """两个目录不能相互印证。"""


def _object(raw) -> dict:
    try:
        body = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return body if isinstance(body, dict) else {}


def _text(value) -> str | None:
    return value if isinstance(value, str) and value else None


def _positive(value) -> bool:
    return type(value) is int and value >= 1


def watched(records, seen: set[str]):
    """逐条转交，顺带记下出现过的环境，免得把段再读一遍。"""
    for r in records:
        seen.add(r["environment"])
        yield r


def one_environment(*seen: set[str]) -> str:
    """每个目录的全部记录须来自同一环境。不同环境的同名事件不能相互印证。"""
    if any(len(s) != 1 for s in seen) or len(set.union(*seen)) != 1 or not seen[0] <= {"prod", "demo", "synthetic"}:
        raise Refused("两个目录须各有已封段的记录，且同属一个环境")
    return next(iter(seen[0]))


def frames(records, series: set[str]) -> tuple[dict, dict[str, dict], set[str]]:
    """帧的统计；指定系列的事件 → {所称系列: 首次收到}；以及代码前缀与所称系列不符的事件。"""
    count, kinds = Counter(), Counter()
    others = Counter()  # 订阅 → 不认识的帧数。订阅可能到后面才认出属于本频道，所以先记下，最后一并核对
    last, content, shared, said, odd, ours, connections = {}, defaultdict(dict), defaultdict(set), defaultdict(dict), set(), set(), set()
    for r in records:
        if r["kind"] != "ws_frame":
            continue
        conn = r["connection_instance_id"]
        connections.add(conn)
        msg = _object(r["raw"])
        kind, sid, seq = msg.get("type"), msg.get("sid"), msg.get("seq")
        body = msg["msg"] if isinstance(msg.get("msg"), dict) else {}
        if kind == "subscribed" and body.get("channel") == CHANNEL and _positive(body.get("sid")):
            ours.add((conn, body["sid"]))
        if isinstance(kind, str) and kind in CONTROL:
            continue
        # 只按顶层的类型与订阅标识归属，不看正文里出现了什么名称
        if not isinstance(kind, str) or kind not in KINDS:
            if _positive(sid) and isinstance(kind, str):
                others[conn, sid] += 1
            else:
                count["unattributed_frame"] += 1  # 读不出类型或订阅，可能属于本频道
            continue
        if kind in KINDS and _positive(sid):
            ours.add((conn, sid))  # 确认帧可能不在所读的段里，已知帧同样能认出订阅
        kinds[kind] += 1
        if not _positive(sid) or not _positive(seq):
            count[f"sequence_{'missing' if any(k not in msg for k in ('sid', 'seq')) and all(_positive(msg[k]) for k in ('sid', 'seq') if k in msg) else 'invalid'}:{kind}"] += 1
        else:
            sub, mark = (conn, sid), (kind, bytes.fromhex(r["raw_sha256"]))
            shared[sub].add(kind)
            if (first := content[sub].setdefault(seq, mark)) != mark:
                count["same_key_other_content:" + "+".join(sorted({first[0], kind}))] += 1
            elif sub in last and seq != last[sub] + 1:
                count["repeated_or_backward" if seq <= last[sub] else "sequence_gaps"] += 1
            last[sub] = max(seq, last.get(sub, seq))
        if kind != EVENT:
            continue
        if "sending_ts_ms" not in msg:
            count["sending_ts_ms_missing"] += 1  # 协议中为可选
        elif not _positive(msg["sending_ts_ms"]):
            count["sending_ts_ms_invalid"] += 1
        # 只用固定字段名，来源多出的字段只计份数，免得带出内容
        count.update(f"field_missing:{k}" for k in REQUIRED if k not in body)
        count.update(f"field_invalid:{k}" for k, t in (REQUIRED | OPTIONAL).items() if k in body and (type(body[k]) is not t or k in ("event_ticker", "series_ticker") and not body[k]))
        count["frames_with_unknown_fields"] += bool(body.keys() - REQUIRED.keys() - OPTIONAL.keys())
        event, name = _text(body.get("event_ticker")), _text(body.get("series_ticker"))
        if event and name and (name in series or event.partition("-")[0] in series):
            said[event].setdefault(name, r["received_at_ns"])
            if event.partition("-")[0] != name:
                odd.add(event)
    if unknown := sum(others[sub] for sub in ours):
        kinds["unknown"] = count["unknown_frame_type"] = unknown
    out = {
        "connections": len(connections), "frames": dict(sorted(kinds.items())), "subscriptions": len(shared), "subscriptions_carrying_events_and_markets": sum({EVENT, MARKET} <= v for v in shared.values()),
        "findings": dict(sorted((+count).items())),
    }  # fmt: skip
    return out, said, odd


def pages(records, series: set[str]) -> tuple[dict[str, dict], int | None, int]:
    """目录页：指定系列的事件 → {所称系列: 首次收到}，最早一页的收到时刻，以及读不出的页或行数。"""
    said, since, bad = defaultdict(dict), None, 0
    for r in records:
        if r["kind"] != "rest_page" or r.get("path") != "/events":
            continue
        since = min(since or r["received_at_ns"], r["received_at_ns"])
        rows = _object(r["raw"]).get("events")
        if not isinstance(rows, list):
            bad += 1
            continue
        for row in rows:
            event, name = (_text(row.get(k)) for k in ("event_ticker", "series_ticker")) if isinstance(row, dict) else (None, None)
            if not event or not name:
                bad += 1
            elif name in series or event.partition("-")[0] in series:
                said[event][name] = min(said[event].get(name, r["received_at_ns"]), r["received_at_ns"])
    return said, since, bad


def compare(heard: dict, listed: dict, series: set[str]) -> dict:
    out = {}
    for s in sorted(series):
        mine = {e for e in heard.keys() | listed.keys() if e.partition("-")[0] == s or s in heard.get(e, ()) or s in listed.get(e, ())}
        both = [e for e in mine if e in heard and e in listed]
        agree = [e for e in both if set(heard[e]) == set(listed[e]) == {s}]
        lag = Counter(next((n for limit, n in LAGS if (listed[e][s] - heard[e][s]) / NS <= limit), "later") for e in agree)
        out[s] = {"events": len(mine), "frame_and_page": len(both), "agree": len(agree), "disagree": len(both) - len(agree), "frame_only": sum(e not in listed for e in mine),
                  "page_only": sum(e not in heard for e in mine), "page_after_frame": dict(sorted(lag.items()))}  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--market-dir", type=Path, required=True)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--series", action="append", required=True)
    a = p.parse_args(argv)
    series = set(a.series)
    try:
        market, reference = SegmentReader(a.market_dir), SegmentReader(a.reference_dir)
        seen = set(), set()
        damaged = len(market.damaged_spans()) + len(reference.damaged_spans())
        out, heard, odd = frames(watched(market.records(), seen[0]), series)
        listed, since, unread = pages(watched(reference.records(), seen[1]), series)
        environment = one_environment(*seen)
    except Refused as e:
        print(f"拒绝: {e}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError, StoreFailed) as e:
        print(f"输入不可用: {type(e).__name__}", file=sys.stderr)
        return 1
    out = {"environment": environment, "damaged_segments": damaged, "unreadable_page_rows": unread} | out | {"unsealed_segments": market.unsealed + reference.unsealed, "events_named_unlike_their_series": len(odd), "events_with_two_series": sum(len(v) > 1 for v in (*heard.values(), *listed.values())),
            "frames_before_the_first_page": sum(min(v.values()) < since for v in heard.values()) if since else len(heard), "series": compare(heard, listed, series)}  # fmt: skip
    bad = [k for k in out["findings"] if k not in NOTED]
    # 损坏段里可能有与现存帧矛盾的内容，查不到就不能说没有
    out["trustworthy"] = not (damaged or unread or bad or odd or out["events_with_two_series"] or any(v["disagree"] for v in out["series"].values()))
    out["every_series_confirmed"] = all(v["agree"] for v in out["series"].values())
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out["trustworthy"] and out["every_series_confirmed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
