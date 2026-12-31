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
    return {"type": kind, "sid": 3, "seq": seq, "msg": {"event_ticker": name, "series_ticker": series, "title": "x"}, **kw}


GOOD = [event(1, E1, "SYNBTC"), event(2, "x", "x", "market_lifecycle_v2"), event(3, E2, "SYNBTC"), event(4, H1, "SYNHIGH"), event(5, "OTHER-1", "OTHER")]
LISTED = [(E1, "SYNBTC"), (E2, "SYNBTC"), (H1, "SYNHIGH")]


@pytest.fixture
def check(tmp_path, capsys):
    def go(frames=GOOD, listed=LISTED, at=30):
        clock = iter(range(T0, T0 + 10**6 * S, S)).__next__
        with SegmentStore(tmp_path / "m", environment="synthetic", clock=clock) as s:
            s.append({"kind": "ws_open", "connection_instance_id": "c1", "received_at_ns": T0})
            for n, f in enumerate(frames):
                conn = f.pop("conn", "c1") if isinstance(f, dict) else "c1"
                s.append({"kind": "ws_frame", "connection_instance_id": conn, "received_at_ns": T0 + n * S, "raw": f if isinstance(f, str) else json.dumps(f)})
        with SegmentStore(tmp_path / "r", environment="synthetic", clock=clock) as s:
            body = {"events": [{"event_ticker": e, "series_ticker": n} for e, n in listed], "cursor": ""}
            s.append({"kind": "rest_page", "source": "kalshi_rest", "path": "/events", "params": {}, "received_at_ns": T0 + at * S, "raw": json.dumps(body)})
        code = tool.main(["--market-dir", str(tmp_path / "m"), "--reference-dir", str(tmp_path / "r"), "--series", "SYNBTC", "--series", "SYNHIGH"])
        text = capsys.readouterr().out
        return code, json.loads(text), text

    return go


def test_frames_confirmed_by_pages_pass_and_only_counts_are_printed(check):
    code, out, text = check()
    assert code == 0 and out["frames"] == {"event_lifecycle": 4, "market_lifecycle_v2": 1} and out["findings"] == {} and out["subscriptions_carrying"] == {"both": 1, "one": 0}
    assert out["series"]["SYNBTC"] == {"events": 2, "frame_and_page": 2, "agree": 2, "disagree": 0, "frame_only": 0, "page_only": 0, "page_after_frame": {"within_1min": 2}}
    assert out["event_frame_fields"] == {"event_ticker,series_ticker,title": 4} and out["frames_before_the_first_page"] == 3
    assert not [x for x in (E1, E2, H1, "30JAN", str(T0)[:8]) if x in text]


@pytest.mark.parametrize(("extra", "finding"), [
    (event(3, H1, "SYNHIGH"), "same_key_other_content:event_lifecycle"),
    (event(2, E1, "SYNBTC"), "same_key_other_content:event_lifecycle+market_lifecycle_v2"),
    (event(None, E1, "SYNBTC"), "unsequenced:event_lifecycle"),
    ({"type": "event_lifecycle", "sid": 3, "seq": 6, "msg": {"event_ticker": E1}}, "event_frames_without_both_tickers"),
    ({"type": "event_lifecycle", "sid": 3, "seq": 6, "msg": "x"}, "event_frames_without_both_tickers"),
])  # fmt: skip
def test_untrustworthy_frames_are_found(check, extra, finding):
    code, out, _ = check([*GOOD, extra])
    assert code == 3 and not out["trustworthy"] and out["findings"][finding] == 1


def test_gaps_repeats_and_other_connections_are_counted_without_failing(check):
    code, out, _ = check([*GOOD, GOOD[4], event(9, "OTHER-2", "OTHER"), {**event(1, "OTHER-3", "OTHER"), "conn": "c2"}, "lifecycle not json"])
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


def test_a_missing_directory_is_refused(tmp_path, capsys):
    assert tool.main(["--market-dir", str(tmp_path), "--reference-dir", str(tmp_path), "--series", "X"]) == 1 and capsys.readouterr().err == "输入不可用: StoreFailed\n"
