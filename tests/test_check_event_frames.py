"""事件帧实录核对工具：只输出份数，任何不可信的迹象都不得返回 0。数据全部合成。"""

import importlib.util
import json
from pathlib import Path

import pytest

from kqr.ingest.segments import SegmentStore

spec = importlib.util.spec_from_file_location("check_event_frames", Path(__file__).parents[1] / "tools/check_event_frames.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

T0, S = 1_893_456_000 * 10**9, 10**9
E1, E2, H1 = "SYNBTC-30JAN011000", "SYNBTC-30JAN011015", "SYNHIGH-30JAN01"


def event(seq, name, series, kind="event_lifecycle", **kw):
    return {"type": kind, "sid": 3, "seq": seq, "sending_ts_ms": 1, "msg": {"event_ticker": name, "series_ticker": series, "title": "x", "subtitle": "", "exchange_index": 0, "collateral_return_type": ""}, **kw}


GOOD = [event(1, E1, "SYNBTC"), event(2, "x", "x", "market_lifecycle_v2"), event(3, E2, "SYNBTC"), event(4, H1, "SYNHIGH"), event(5, "OTHER-1", "OTHER")]
LISTED = [(E1, "SYNBTC"), (E2, "SYNBTC"), (H1, "SYNHIGH")]


@pytest.fixture
def check(tmp_path, capsys):
    def go(frames=GOOD, listed=LISTED, at=30, env=("synthetic", "synthetic"), before=lambda: None):
        clock = iter(range(T0, T0 + 10**6 * S, S)).__next__
        with SegmentStore(tmp_path / "m", environment=env[0], clock=clock) as s:
            s.append({"kind": "ws_open", "connection_instance_id": "c1", "received_at_ns": T0})
            for n, f in enumerate(frames):
                conn = f.pop("conn", "c1") if isinstance(f, dict) else "c1"
                s.append({"kind": "ws_frame", "connection_instance_id": conn, "received_at_ns": T0 + n * S, "raw": f if isinstance(f, str) else json.dumps(f)})
        with SegmentStore(tmp_path / "r", environment=env[1], clock=clock) as s:
            body = {"events": [{"event_ticker": e, "series_ticker": n} for e, n in listed], "cursor": ""}
            s.append({"kind": "rest_page", "source": "kalshi_rest", "path": "/events", "params": {}, "received_at_ns": T0 + at * S, "raw": json.dumps(body)})
        before()
        code = tool.main(["--market-dir", str(tmp_path / "m"), "--reference-dir", str(tmp_path / "r"), "--series", "SYNBTC", "--series", "SYNHIGH"])
        text = capsys.readouterr().out
        return code, json.loads(text) if text else None, text

    return go


def test_frames_confirmed_by_pages_pass_and_only_counts_are_printed(check):
    code, out, text = check()
    assert code == 0 and out["frames"] == {"event_lifecycle": 4, "market_lifecycle_v2": 1} and out["findings"] == {} and out["subscriptions_carrying_events_and_markets"] == out["subscriptions"] == 1 and out["environment"] == "synthetic"
    assert out["series"]["SYNBTC"] == {"events": 2, "frame_and_page": 2, "agree": 2, "disagree": 0, "frame_only": 0, "page_only": 0, "page_after_frame": {"within_1min": 2}}
    assert out["frames_before_the_first_page"] == 3
    assert not [x for x in (E1, E2, H1, "30JAN", str(T0)[:8]) if x in text]


def without(key):
    return {k: v for k, v in event(6, E1, "SYNBTC").items() if k != key}


def but(seq=6, drop=None, **msg):
    f = event(seq, E1, "SYNBTC")
    f["msg"] = {k: v for k, v in {**f["msg"], **msg}.items() if k != drop}
    return f


@pytest.mark.parametrize(("extra", "finding"), [
    (event(3, H1, "SYNHIGH"), "same_key_other_content:event_lifecycle"),
    (event(2, E1, "SYNBTC"), "same_key_other_content:event_lifecycle+market_lifecycle_v2"),
    (event(4, "x", "x", "event_fee_update"), "same_key_other_content:event_fee_update+event_lifecycle"),
    (event(None, E1, "SYNBTC"), "sequence_invalid:event_lifecycle"),
    (event(-1, E1, "SYNBTC"), "sequence_invalid:event_lifecycle"),
    (event(True, E1, "SYNBTC"), "sequence_invalid:event_lifecycle"),
    ({**event(6, E1, "SYNBTC"), "sid": 0}, "sequence_invalid:event_lifecycle"),
    (without("seq"), "sequence_missing:event_lifecycle"),
    (without("sid"), "sequence_missing:event_lifecycle"),
    ({k: v for k, v in event(6, "x", "x", "market_lifecycle_v2").items() if k != "seq"}, "sequence_missing:market_lifecycle_v2"),
    (event(True, "x", "x", "market_lifecycle_v2"), "sequence_invalid:market_lifecycle_v2"),
    (event(-1, "x", "x", "market_lifecycle_v2"), "sequence_invalid:market_lifecycle_v2"),
    (event(None, "x", "x", "market_lifecycle_v2"), "sequence_invalid:market_lifecycle_v2"),
    ({k: v for k, v in event(-1, "x", "x", "market_lifecycle_v2").items() if k != "sid"}, "sequence_invalid:market_lifecycle_v2"),
    ({**event(6, E1, "SYNBTC"), "sending_ts_ms": "1"}, "sending_ts_ms_invalid"),
    ({**event(6, E1, "SYNBTC"), "sending_ts_ms": -1}, "sending_ts_ms_invalid"),
    (but(drop="series_ticker"), "field_missing:series_ticker"),
    (but(drop="exchange_index"), "field_missing:exchange_index"),
    (but(event_ticker=""), "field_invalid:event_ticker"),
    (but(strike_date="x"), "field_invalid:strike_date"),
    ("not json", "unattributed_frame"),
    ({"type": "secret_kind", "sid": "3", "seq": 6, "msg": {}}, "unattributed_frame"),
    ({"type": ["event_lifecycle"], "sid": 3, "seq": 6, "msg": {}}, "unattributed_frame"),
    ({"type": "event_lifecycle", "sid": 3, "seq": 6, "msg": "x"}, "field_missing:event_ticker"),
])  # fmt: skip
def test_untrustworthy_frames_are_found(check, extra, finding):
    code, out, _ = check([*GOOD, extra])
    assert code == 3 and not out["trustworthy"] and out["findings"][finding] == 1


def test_an_unknown_frame_type_on_the_same_subscription_is_found(check):
    """订阅回应给出标识后，该订阅上的任何帧都占序号；别的订阅的盘口帧不看。"""
    said = {"type": "subscribed", "id": 1, "msg": {"channel": "market_lifecycle_v2", "sid": 3}}
    other = {"type": "orderbook_delta", "sid": 4, "seq": 1, "msg": {}}
    code, out, text = check([said, other, *GOOD, {"type": "secret_kind", "sid": 3, "seq": 6, "msg": {}}])
    assert code == 3 and out["findings"] == {"unknown_frame_type": 1} and out["frames"]["unknown"] == 1 and "secret_kind" not in text


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("reply", [False, True])
@pytest.mark.parametrize("odd", [{"type": "secret_kind"}, {"type": "event_lifecycle_secret"}, {"type": "secret_kind", "msg": {"was": "event_lifecycle", "sid": 9}}, {"msg": {"type": "event_lifecycle"}, "type": "secret_kind"}])
def test_an_unknown_type_on_the_subscription_is_found_in_either_order(check, first, reply, odd):
    """归属只看顶层类型与订阅标识，与名称是否相似、正文内容、有没有确认帧、先后次序都无关。别的订阅与控制回应不误报。"""
    odd = {"sid": 3, "seq": 6, "msg": {}} | odd
    book = [{"type": "orderbook_delta", "sid": 4, "seq": n, "msg": {"x": "event_lifecycle"}} for n in (1, 2)]
    said = [{"type": "subscribed", "id": 1, "msg": {"channel": "market_lifecycle_v2", "sid": 3}}] if reply else []
    code, out, text = check([*book, *said, {"type": "ok", "id": 2, "sid": 3, "seq": 1}, *([odd, *GOOD] if first else [*GOOD, odd]), *book])
    assert code == 3 and out["findings"] == {"unknown_frame_type": 1} and out["frames"]["unknown"] == 1 and "secret" not in text


@pytest.mark.parametrize("first", [False, True])
def test_two_connections_using_the_same_sid_do_not_mix(check, first):
    """订阅标识只在一条连接内有意义：另一连接上同号的订阅是别的频道，那里的未知类型与序号都与本频道无关。"""
    other = [{"type": "subscribed", "id": 1, "conn": "c2", "msg": {"channel": "orderbook_delta", "sid": 3}}, *({"type": "secret_kind", "sid": 3, "seq": n, "msg": {}, "conn": "c2"} for n in (1, 9))]
    code, out, _ = check([*other, *GOOD] if first else [*GOOD, *other])
    assert code == 0 and out["findings"] == {} and out["connections"] == 2 and out["subscriptions"] == 1


@pytest.mark.parametrize(("conn", "findings"), [("c1", {"same_key_other_content:event_lifecycle": 1}), ("c2", {})])
def test_the_same_key_with_other_content_is_only_a_conflict_within_one_connection(check, conn, findings):
    code, out, _ = check([*GOOD, {**event(1, E2, "SYNBTC"), "conn": conn}])
    assert (code, out["findings"]) == (3 if findings else 0, findings)


def test_every_documented_frame_of_the_channel_shares_the_sequence(check):
    code, out, _ = check([*GOOD, *(event(n, "x", "x", k) for n, k in enumerate(("event_fee_update", "event_finalized", "milestone_updated"), 6))])
    assert code == 0 and out["findings"] == {} and len(out["frames"]) == 5


def test_an_optional_time_and_extra_fields_are_noted_without_failing_or_leaking(check):
    f = but(secret_name=1)
    del f["sending_ts_ms"]
    code, out, text = check([*GOOD, f])
    assert code == 0 and out["findings"] == {"frames_with_unknown_fields": 1, "sending_ts_ms_missing": 1} and "secret_name" not in text


@pytest.mark.parametrize("env", [("prod", "demo"), ("demo", "synthetic")])
def test_two_environments_never_confirm_each_other(check, env):
    code, out, _ = check(env=env)
    assert code == 1 and out is None


def test_a_directory_mixing_environments_or_empty_is_refused(tmp_path, check):
    def mix():
        with SegmentStore(tmp_path / "x", environment="demo") as s:
            s.append({"kind": "ws_frame", "connection_instance_id": "c", "received_at_ns": T0, "raw": "{}"})
        for f in (tmp_path / "x" / "sealed").iterdir():
            (tmp_path / "m" / "sealed" / f.name).write_bytes(f.read_bytes())

    assert check(before=mix)[0] == 1
    for name in ("e", "f"):
        with SegmentStore(tmp_path / name, environment="synthetic"):
            pass
    assert tool.main(["--market-dir", str(tmp_path / "e"), "--reference-dir", str(tmp_path / "f"), "--series", "X"]) == 1


def test_a_damaged_segment_blocks_the_verdict(tmp_path, check):
    def damage():
        (tmp_path / "m" / "damaged").mkdir(exist_ok=True)
        (tmp_path / "m" / "damaged" / "lost-000000000009.jsonl").write_bytes(b"{broken")

    code, out, _ = check(before=damage)
    assert code == 3 and out["damaged_segments"] == 1 and not out["trustworthy"]


def test_gaps_repeats_and_other_connections_are_counted_without_failing(check):
    code, out, _ = check([*GOOD, GOOD[4], event(9, "OTHER-2", "OTHER"), {**event(1, "OTHER-3", "OTHER"), "conn": "c2"}])
    assert code == 0 and out["findings"] == {"repeated_or_backward": 1, "sequence_gaps": 1}


def test_a_page_naming_another_series_is_a_disagreement(check):
    code, out, _ = check(listed=[(E1, "SYNETH"), *LISTED[1:]])
    assert code == 3 and not out["trustworthy"] and out["series"]["SYNBTC"]["disagree"] == 1


def test_a_code_unlike_its_series_is_found_even_when_both_sources_agree(check):
    code, out, _ = check([*GOOD, event(6, "ODD-1", "SYNBTC")], [*LISTED, ("ODD-1", "SYNBTC")])
    assert code == 3 and out["events_named_unlike_their_series"] == 1


def test_a_series_without_a_confirmed_event_is_not_enough(check):
    code, out, _ = check(listed=LISTED[:2], at=-5)
    assert code == 3 and out["trustworthy"] and not out["every_series_confirmed"]
    assert out["series"]["SYNHIGH"]["frame_only"] == 1 and out["series"]["SYNBTC"]["page_after_frame"] == {"page_first": 2} and out["frames_before_the_first_page"] == 0


def test_an_unreadable_page_row_blocks_the_verdict(check):
    code, out, _ = check(listed=[*LISTED, ("ODD-1", None)])
    assert code == 3 and out["unreadable_page_rows"] == 1 and not out["trustworthy"] and out["every_series_confirmed"]


def test_a_missing_directory_is_refused(tmp_path, capsys):
    assert tool.main(["--market-dir", str(tmp_path), "--reference-dir", str(tmp_path), "--series", "X"]) == 1 and capsys.readouterr().err == "输入不可用: StoreFailed\n"
