"""核对 event_lifecycle 帧能否作为事件所属系列的证据，在录制机器上离线只读运行。输出只有份数、字段名与是否一致，不含代码、价格或时刻，可以转述。

用法：python tools/check_event_frames.py --market-dir <盘口录制> --reference-dir <参考数据录制> --series KXBTC15M --series KXHIGHNY --series KXHIGHCHI
只读已封段的记录，录制中的目录也可用；未封段的部分不计，份数列在 unsealed_segments。

退出码：0 没有发现帧不可信，且每个指定系列都有帧与目录页相互印证；3 有矛盾、帧不合预期或证据不足；1 输入不可用。
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.ingest.segments import SegmentReader, StoreFailed  # noqa: E402

KINDS, NS = ("event_lifecycle", "market_lifecycle_v2"), 10**9
LAGS = ((0, "page_first"), (60, "within_1min"), (660, "within_11min"), (3600, "within_1h"))  # 参考录制每 600 秒一轮


def _object(raw) -> dict:
    try:
        body = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return body if isinstance(body, dict) else {}


def _text(value) -> str | None:
    return value if isinstance(value, str) and value else None


def frames(records, series: set[str]) -> tuple[dict, dict[str, dict], set[str]]:
    """帧的统计；指定系列的事件 → {所称系列: 首次收到}；以及代码前缀与所称系列不符的事件。"""
    count, kinds, fields, types = Counter(), Counter(), Counter(), Counter()
    last, content, shared, said, odd = {}, {}, defaultdict(set), defaultdict(dict), set()
    for r in records:
        if r["kind"] == "ws_open":
            count["connections"] += 1
        if r["kind"] != "ws_frame" or "lifecycle" not in r["raw"]:
            continue
        msg = _object(r["raw"])
        kind = msg.get("type")
        if kind not in KINDS:
            continue
        kinds[kind] += 1
        sid, seq = msg.get("sid"), msg.get("seq")
        if type(sid) is not int or type(seq) is not int:
            count[f"unsequenced:{kind}"] += 1
        else:
            sub = r["connection_instance_id"], sid
            shared[sub].add(kind)
            mark = int(r["raw_sha256"][:15], 16) * 2 + KINDS.index(kind)  # 该频道含全站市场，只留摘要前缀以省内存
            if (first := content.setdefault(sub, {}).setdefault(seq, mark)) != mark:
                count["same_key_other_content:" + "+".join(sorted({KINDS[first % 2], kind}))] += 1
            elif sub in last and seq != last[sub] + 1:
                count["repeated_or_backward" if seq <= last[sub] else "sequence_gaps"] += 1
            last[sub] = max(seq, last.get(sub, seq))
        if kind != "event_lifecycle":
            continue
        body = msg.get("msg") if isinstance(msg.get("msg"), dict) else {}
        fields[",".join(sorted(map(str, body)))] += 1
        types[type(msg.get("sending_ts_ms")).__name__] += 1
        event, name = _text(body.get("event_ticker")), _text(body.get("series_ticker"))
        if event is None or name is None:
            count["event_frames_without_both_tickers"] += 1
        elif name in series or event.partition("-")[0] in series:
            said[event].setdefault(name, r["received_at_ns"])
            if event.partition("-")[0] != name:
                odd.add(event)
    out = {
        "connections": count.pop("connections", 0), "frames": dict(sorted(kinds.items())), "event_frame_fields": dict(fields.most_common(10)), "event_frame_sending_ts_ms": dict(types),
        "subscriptions_carrying": {"both": sum(len(v) == 2 for v in shared.values()), "one": sum(len(v) == 1 for v in shared.values())}, "findings": dict(sorted(count.items())),
    }  # fmt: skip
    return out, said, odd


def pages(records, series: set[str]) -> tuple[dict[str, dict], int]:
    """目录页：指定系列的事件 → {所称系列: 首次收到}，以及最早一页的收到时刻。"""
    said, since = defaultdict(dict), None
    for r in records:
        if r["kind"] != "rest_page" or r.get("path") != "/events":
            continue
        since = min(since or r["received_at_ns"], r["received_at_ns"])
        rows = _object(r["raw"]).get("events")
        for row in rows if isinstance(rows, list) else ():
            event, name = (_text(row.get(k)) for k in ("event_ticker", "series_ticker")) if isinstance(row, dict) else (None, None)
            if event and name and (name in series or event.partition("-")[0] in series):
                said[event][name] = min(said[event].get(name, r["received_at_ns"]), r["received_at_ns"])
    return said, since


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
        out, heard, odd = frames(market.records(), series)
        listed, since = pages(reference.records(), series)
    except (OSError, ValueError, KeyError, TypeError, StoreFailed) as e:
        print(f"输入不可用: {type(e).__name__}", file=sys.stderr)
        return 1
    out |= {"unsealed_segments": market.unsealed + reference.unsealed, "events_named_unlike_their_series": len(odd), "events_with_two_series": sum(len(v) > 1 for v in (*heard.values(), *listed.values())),
            "frames_before_the_first_page": sum(min(v.values()) < since for v in heard.values()) if since else len(heard), "series": compare(heard, listed, series)}  # fmt: skip
    # 缺号只说明漏收，不影响已收到的帧是否可信，所以列出而不判失败
    bad = [k for k in out["findings"] if k not in ("sequence_gaps", "repeated_or_backward", "unsequenced:market_lifecycle_v2")]
    out["trustworthy"] = not (bad or odd or out["events_with_two_series"] or any(v["disagree"] for v in out["series"].values()))
    out["every_series_confirmed"] = all(v["agree"] for v in out["series"].values())
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out["trustworthy"] and out["every_series_confirmed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
