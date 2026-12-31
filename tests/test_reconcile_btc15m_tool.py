"""结算复算命令：从两个目录读取，只输出份数。指数与合约全部合成。"""

import importlib.util
import json
import random
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest
from test_cfbench import keys  # noqa: F401  夹具
from test_cfbench_history import START, Source, iso, run, span  # noqa: F401  夹具

from kqr.ingest.segments import SegmentStore

spec = importlib.util.spec_from_file_location("reconcile_btc15m", Path(__file__).parents[1] / "tools/reconcile_btc15m.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

QUARTER, FIRST = 900, START + 3600  # 前一小时只供开盘前的窗口


def walk(hours=3):
    rng, value, out = random.Random(5), 6_000_000, {}
    for ms in range(START * 1000, (START + hours * 3600) * 1000, 200):
        value += rng.randrange(-300, 301)
        out[ms] = value
    # 把一个窗口的均值调成恰好半分且前一位为偶数，否则分不出两种四舍五入
    end = FIRST + QUARTER
    total = sum(out[s * 1000] for s in range(end - 59, end + 1))
    out[end * 1000] += (30 - total) % 120
    return {ms: f"{v // 100}.{v % 100:02}" for ms, v in out.items()}


INDEX = walk()


def average(end):
    """(收盘−60, 收盘] 内 60 个整秒点的均值，四舍五入到两位。"""
    total = sum(Decimal(INDEX[s * 1000]) for s in range(end - 59, end + 1))
    return str((total / 60).quantize(Decimal("0.01"), ROUND_HALF_UP))


def contract(end, **kw):
    target, final = average(end - QUARTER), average(end)
    return {"ticker": f"KXBTC15M-T{end}", "event_ticker": f"KXBTC15M-E{end}", "open_time": iso(end - QUARTER), "close_time": iso(end), "floor_strike": json.loads(target, parse_float=float),
            "expiration_value": final, "result": "yes" if Decimal(final) >= Decimal(target) else "no", **kw}  # fmt: skip


ENDS = range(FIRST + QUARTER, FIRST + 3600 + 1, QUARTER)


@pytest.fixture
def check(tmp_path, run, capsys):  # noqa: F811
    def go(rows, *args, hours=(0, 3), index=None, first=FIRST, last=FIRST + 3600):
        source = Source()
        for h in range(3):
            start = START + h * 3600
            source.answers[start] = {"data": {"payload": [{"time": ms, "value": v} for ms, v in (index or INDEX).items() if start * 1000 <= ms < (start + 3600) * 1000]}}
        assert run(source, *span(*hours), "--data-dir", tmp_path / "i") == 0
        with SegmentStore(tmp_path / "c", environment="synthetic") as s:
            for n, page in enumerate(rows if isinstance(rows[0], list) else [rows]):
                s.append({"kind": "rest_page", "source": "kalshi_rest", "path": "/historical/markets", "params": {}, "received_at_ns": n + 1, "raw": json.dumps({"markets": page, "cursor": ""})})
        capsys.readouterr()
        t = lambda s: contract(s)["close_time"]  # noqa: E731
        code = tool.main(["--index-dir", str(tmp_path / "i"), "--catalog-dir", str(tmp_path / "c"), "--from", t(first), "--to", t(last), *args])
        text = capsys.readouterr().out
        return code, json.loads(text), text

    return go


TRUTH = "last,close_inclusive,half_up"


def test_the_convention_used_is_found_and_no_value_is_printed(check):
    code, out, text = check([contract(e) for e in ENDS])
    assert (code, out["convention"], out["contracts"], out["compared"], out["quarters"]) == (0, TRUTH, 4, 4, 4)
    assert out["agrees_with_every_contract"] and out["covers_every_quarter"] and out["no_anomalies"] and len(out["candidates"]) == 18
    assert out["candidates"][TRUTH] == {"matched": 4, "mismatched": 0, "unresolved": {}, "target_mismatched": 0, "target_unresolved": 0}
    values = {v for e in (*ENDS, FIRST) for v in (average(e), average(e).split(".")[0])}
    assert not [v for v in values if v in text]


def test_a_frozen_convention_is_judged_alone(check):
    rows = [contract(e) for e in ENDS]
    code, out, _ = check(rows, "--frozen", TRUTH)
    assert (code, out["mode"], list(out["candidates"])) == (0, "holdout", [TRUTH])


def test_a_wrong_frozen_convention_fails(check):
    code, out, _ = check([contract(e) for e in ENDS], "--frozen", "first,close_exclusive,down")
    assert code == 3 and not out["agrees_with_every_contract"] and list(out["candidates"]) == ["first,close_exclusive,down"]


def test_hours_never_fetched_are_excluded_and_counted_apart_from_missing_points(check):
    code, out, _ = check([contract(e) for e in ENDS], hours=(0, 2))  # 最后一份的收盘点在第三个小时
    assert (code, out["contracts"], out["compared"], out["index_not_fetched"], out["covers_every_quarter"]) == (3, 4, 3, 1, False)


def test_missing_points_are_unresolved_not_a_mismatch(check):
    gap = {ms: v for ms, v in INDEX.items() if ms != (FIRST + QUARTER - 10) * 1000}
    code, out, _ = check([contract(e) for e in ENDS], index=gap)
    assert code == 3 and out["convention"] is None and out["compared"] == 4 and out["index_not_fetched"] == 0
    assert out["candidates"][TRUTH]["matched"] == 3 and out["candidates"][TRUTH]["unresolved"] == {"local_incomplete": 1}


def test_unusual_contracts_are_counted_never_silently_dropped(check):
    a, b, c, d = (contract(e) for e in ENDS)
    pages = [[a, {**b, "result": "", "expiration_value": ""}, c], [{**c, "expiration_value": "1.00"}, {**d, "close_time": "x"}, {**a, "ticker": "Z", "event_ticker": "KXBTC-1"}]]
    code, out, _ = check(pages)
    assert code == 3 and out["skipped"] == {"not_settled": 1, "published_values_changed": 1, "unreadable_time": 1} and out["contracts"] == 2 and not out["covers_every_quarter"]


def test_a_result_that_contradicts_the_published_values_blocks_the_verdict(check):
    rows = [contract(e) for e in ENDS]
    rows[0]["result"] = "no" if rows[0]["result"] == "yes" else "yes"
    code, out, _ = check(rows)
    assert (code, out["convention"], out["no_anomalies"], out["result_mismatched"]) == (3, TRUTH, False, 1)


@pytest.mark.parametrize("args", [["--from", "2030-01-01T00:00:01Z", "--to", "2030-01-01T01:00:00Z"], ["--from", "2030-01-01T01:00:00Z", "--to", "2030-01-01T01:00:00Z"],
                                  ["--from", "2030-01-01T00:00:00Z", "--to", "2030-01-01T01:00:00Z", "--frozen", "last"]])  # fmt: skip
def test_bad_arguments_are_refused(args):
    with pytest.raises(SystemExit) as e:
        tool.main(["--index-dir", "x", "--catalog-dir", "y", *args])
    assert e.value.code == 2
