import traceback

import pytest
from helpers import http_server, market

from kqr.catalog.markets import merge_markets
from kqr.ingest.__main__ import main
from kqr.ingest.catalog import capture_series
from kqr.ingest.rest import Endpoint, PaginationError, ReadClient, RequestFailed, RequestRefused, Signer, paginate
from kqr.ingest.scopes import ScopeRefused, require_read_only
from kqr.ingest.segments import SegmentStore

SECRET = "synthetic-signature-value"
PROOF = {"api_keys": [{"api_key_id": "me", "scopes": ["read"]}]}


def signer(key_id, log=None, actual=None):
    def sign(path):
        (log if log is not None else []).append((key_id, path.rsplit("/", 1)[1]))
        return {"KALSHI-ACCESS-KEY": actual or key_id, "KALSHI-ACCESS-SIGNATURE": SECRET}

    return Signer(key_id, sign)


def client(port, **kw):
    kw.setdefault("sleep", lambda s: None)
    return ReadClient(Endpoint("synthetic", port), **kw)


def pages(table):
    """table: 游标 -> (市场列表, 下一游标)；未知游标静默返回第一页，与真实接口一致。"""

    def respond(path, q, n):
        if path == "/historical/cutoff":
            return 200, {}, {"market_settled_ts": "2030-01-01T00:00:00Z"}
        rows, nxt = table[path].get(q.get("cursor", ""), table[path][""])
        return 200, {}, {"markets": rows, "cursor": nxt}

    return respond


def walk(port, resume=None):
    return [[m["ticker"] for m in p.items] for p in paginate(client(port), "/markets", {}, items="markets", key="ticker", resume=resume)]


M = {t: market(f"SYN-{t}") for t in "ABCDE"}


def test_a1_two_sides_one_definition_and_boundary_repeat(tmp_path):
    later = market("SYN-B", open_interest_fp="9.00", status="finalized", result="yes")  # 仅易变与标签不同
    moved = market("SYN-C", close_time="2030-01-01T14:55:00Z")  # 定义不同，各自保留
    table = {"/markets": {"": ([M["A"], M["B"]], "x"), "x": ([M["B"], M["C"]], "")}, "/historical/markets": {"": ([later, moved], "")}}
    with http_server(pages(table)) as (port, seen), SegmentStore(tmp_path, environment="synthetic") as s:
        capture_series(s, client(port), "SYN")
        defs, obs = merge_markets(s.records())
    assert sorted(k[1] for k in defs) == ["SYN-A", "SYN-B", "SYN-C", "SYN-C"]
    assert len(obs) == 6
    order = [p.removeprefix("/trade-api/v2") for _, p, _, _ in seen]
    assert order.index("/markets") < order.index("/historical/markets")
    assert order[0] == order[-1] == "/historical/cutoff"


def test_number_format_does_not_create_versions():
    recs = [{"kind": "rest_page", "path": "/markets", "environment": "synthetic", "received_at_ns": 0, "ingest_seq": i, "raw_ref": "x",
             "raw": '{"markets":[{"ticker":"SYN-A","floor_strike":%s}]}' % n} for i, n in enumerate(("60000", "60000.0", "60000.5"))]
    assert len(merge_markets(recs)[0]) == 2


@pytest.mark.parametrize("table", [
    {"": ([M["A"], M["B"]], "bad")},  # 损坏游标返回第一页
    {"": ([M["A"]], "x"), "x": ([M["B"]], "y"), "y": ([M["C"]], "x")},  # 游标成环
    {"": ([M["A"]], "x"), "x": ([M["B"], M["C"]], "y"), "y": ([M["C"]], "z"), "z": ([M["D"]], "")},  # 整页重复
])
def test_n1_bad_cursor_stops(table):
    with http_server(pages({"/markets": table})) as (port, seen):
        with pytest.raises(PaginationError):
            walk(port)
        assert len(seen) <= 4


def test_resume_replays_last_page_and_rejects_stale_cursor():
    table = {"": ([M["A"], M["B"]], "x"), "x": ([M["C"]], "y"), "y": ([M["D"]], "")}
    with http_server(pages({"/markets": table})) as (port, _):
        cps = [p.checkpoint for p in paginate(client(port), "/markets", {}, items="markets", key="ticker")]
        assert walk(port, cps[1]) == [["SYN-C"], ["SYN-D"]]
        with pytest.raises(PaginationError):
            walk(port, {**cps[1], "cursor": "expired"})


def test_interrupted_capture_resumes_from_checkpoint(tmp_path):
    table = {"/markets": {"": ([M["A"]], "x"), "x": ([M["B"]], "y"), "y": ([M["C"]], "")}, "/historical/markets": {"": ([], "")}}
    ok, broken = pages(table), [True]

    def respond(path, q, n):
        return (400, {}, {}) if broken[0] and q.get("cursor") == "y" else ok(path, q, n)

    with http_server(respond) as (port, seen):
        with SegmentStore(tmp_path, environment="synthetic") as s, pytest.raises(RequestFailed):
            capture_series(s, client(port), "SYN", pages_per_segment=1)
        broken[0], mark = False, len(seen)
        with SegmentStore(tmp_path, environment="synthetic") as s:
            capture_series(s, client(port), "SYN", pages_per_segment=1)
            assert len(merge_markets(s.records())[0]) == 3
        assert [q.get("cursor") for _, p, q, _ in seen[mark:] if p.endswith("v2/markets")] == ["x", "y"]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a4_backoff_is_exponential_and_bounded(status):
    waits = []
    with http_server(lambda *a: (status, {}, {})) as (port, seen), pytest.raises(RequestFailed):
        client(port, max_attempts=4, base_delay_s=1, sleep=waits.append).get("/markets")
    assert len(seen) == 4 and len(waits) == 3
    assert all(2**i / 2 <= w <= 2**i for i, w in enumerate(waits))


def test_a4_retry_after():
    waits = []
    with http_server(lambda p, q, n: (429, {"Retry-After": "7"}, {}) if n == 1 else (200, {}, {})) as (port, _):
        client(port, sleep=waits.append).get("/markets")
    assert waits == [7.0]
    with http_server(lambda *a: (429, {"Retry-After": "3600"}, {})) as (port, seen), pytest.raises(RequestFailed):
        client(port).get("/markets")
    assert len(seen) == 1  # 不提前重试


@pytest.mark.parametrize("status", [429, 503])
def test_首次即要求长等待时保留实际状态(status):
    with http_server(lambda *a: (status, {"Retry-After": "3600"}, {})) as (port, seen), pytest.raises(RequestFailed) as e:
        client(port).get("/markets")
    assert (e.value.status, e.value.retry_after_s, len(seen)) == (status, 3600, 1)


def test_失败时把服务端要求的等待时长交给调用方():
    date = "Fri, 01 Jan 2027 00:05:00 GMT"  # 时钟为 00:00:00
    for status, header, want in ((429, "300", 300), (429, date, 300), (503, "7", 7), (404, "9", 9), (429, "0", 0), (429, "-5", 0), (429, "inf", None), (429, "nan", None), (429, "x", None), (429, None, None)):
        with http_server(lambda *a: (status, {"Retry-After": header} if header else {}, {})) as (port, _), pytest.raises(RequestFailed) as e:
            client(port, max_attempts=1, clock=lambda: 1798761600 * 10**9).get("/markets")
        assert (e.value.status, e.value.retry_after_s) == (status, want), header


def test_client_errors_not_retried():
    with http_server(lambda *a: (400, {}, {})) as (port, seen), pytest.raises(RequestFailed):
        client(port).get("/markets")
    assert len(seen) == 1


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a6_redirect_refused_and_target_untouched(status):
    with http_server(lambda *a: (200, {}, {})) as (other, reached):
        moved = (status, {"Location": f"http://127.0.0.1:{other}/steal"}, {})
        with http_server(lambda path, q, n: (200, {}, PROOF) if path == "/api_keys" else moved) as (port, seen):
            c = client(port, signer=signer("me"))
            c.require_read_only()
            seen.clear()
            with pytest.raises(RequestRefused) as e:
                c.get("/markets")
    assert len(seen) == 1 and seen[0][3]["KALSHI-ACCESS-SIGNATURE"] == SECRET
    assert reached == []
    assert SECRET not in "".join(traceback.format_exception(e.value)) + repr(c)


def test_a6_hosts_and_paths_are_fixed():
    for args in (("prod", 1234), ("staging",), ("",), ("synthetic",)):
        with pytest.raises(RequestRefused):
            Endpoint(*args)
    assert Endpoint("prod").connect(1).host == "external-api-read.kalshi.com"
    for path in ("markets", "//evil.example/x", "/../x", "/a?b=c", "/a@b", "http://evil.example", "/portfolio/balance", "/portfolio/orders", "/api_keys", "/markets/../portfolio/balance", "/markets/..", "/account/limits"):
        with pytest.raises(RequestRefused):
            client(1).get(path)
    assert not [m for m in ("post", "put", "delete", "patch", "request") if hasattr(ReadClient, m)]


@pytest.mark.parametrize("scopes,ok", [
    (["read"], True), (["read", "read"], True), (["read", "write"], False), (["read", "write::trade"], False), (["write::transfer"], False),
    (["read", "write::anything_new"], False), (["read", "read::portfolio_balance"], False), (["read::portfolio_balance"], False),
    (["read", "mystery"], False), ([], False), (None, False), ("read", False), ([None], False),
])
def test_a5_scope_table(scopes, ok):
    payload = {"api_keys": [{"api_key_id": "other", "scopes": ["read", "write"]}, {"api_key_id": "me-1234", "scopes": scopes}]}
    if ok:
        return require_read_only(payload, "me-1234")
    with pytest.raises(ScopeRefused) as e:
        require_read_only(payload, "me-1234")
    assert "me-1234" not in str(e.value)


@pytest.mark.parametrize("payload", [None, {}, {"api_keys": None}, {"api_keys": []}, {"api_keys": [{"api_key_id": "x", "scopes": ["read"]}]}])
def test_a5_no_proof_is_refused(payload):
    with pytest.raises(ScopeRefused):
        require_read_only(payload, "me")


def test_a5_public_mode_runs_without_key(tmp_path, capsys):
    table = {"/markets": {"": ([M["A"]], "")}, "/historical/markets": {"": ([], "")}}
    with http_server(pages(table)) as (port, seen):
        assert main(["--environment", "synthetic", "--loopback-port", str(port), "--series", "SYN", "--data-dir", str(tmp_path)]) == 0
        assert not [h for *_, h in seen if any(k.upper().startswith("KALSHI") for k in h)]
    with http_server(lambda *a: (404, {}, {})) as (port, _):
        assert main(["--environment", "synthetic", "--loopback-port", str(port), "--series", "SYN", "--data-dir", str(tmp_path)]) == 1
    assert "404" in capsys.readouterr().err


def test_a5_key_proof_is_checked_but_never_exposed():
    with http_server(lambda *a: (200, {}, PROOF)) as (port, seen):
        assert client(port, signer=signer("me")).require_read_only() is None
        assert seen[0][1].endswith("/api_keys")
        with pytest.raises(ScopeRefused):
            client(port).require_read_only()
    for reply in ((401, {}, {}), (200, {}, "not json"), (200, {}, {})):
        with http_server(lambda *a, r=reply: r) as (port, _), pytest.raises(ScopeRefused):
            client(port, signer=signer("me")).require_read_only()


def test_a5_nothing_is_signed_before_scope_is_proved():
    log, reply = [], [PROOF]
    with http_server(lambda *a: (200, {}, reply[0])) as (port, seen):
        c = client(port, signer=signer("me", log))
        with pytest.raises(RequestRefused):
            c.get("/markets")
        assert log == [] and seen == []
        c.require_read_only()
        c.get("/markets")
        reply[0] = {"api_keys": [{"api_key_id": "me", "scopes": ["read", "write::trade"]}]}  # 复核时权限变宽，立即失去资格
        with pytest.raises(ScopeRefused):
            c.require_read_only()
        with pytest.raises(RequestRefused):
            c.get("/markets")
    assert [p for _, p in log] == ["api_keys", "markets", "api_keys"]


def test_a5_proof_is_bound_to_signer_and_endpoint():
    two = {"api_keys": [{"api_key_id": "ro", "scopes": ["read"]}, {"api_key_id": "rw", "scopes": ["read", "write"]}]}
    log = []
    with http_server(lambda *a: (200, {}, two)) as (port, _), http_server(lambda *a: (200, {}, two)) as (other, reached):
        c = client(port, signer=signer("ro", log, actual="rw"))  # 声明与实际签名身份不一致
        with pytest.raises(RequestRefused):
            c.require_read_only()
        c = client(port, signer=signer("ro", log))
        c.require_read_only()
        c.get("/markets")
        mine, c.signer = c.signer, signer("rw", log)
        with pytest.raises(RequestRefused):
            c.get("/markets")
        with pytest.raises(ScopeRefused):
            c.require_read_only()
        c.signer = mine
        c.require_read_only()
        for endpoint in (Endpoint("synthetic", other), Endpoint("demo")):
            c.endpoint = endpoint
            with pytest.raises(RequestRefused):
                c.get("/markets")
    assert reached == [] and ("rw", "markets") not in log
    assert "ro" not in repr(mine) and SECRET not in repr(c)


def test_a5_identity_and_endpoint_are_fixed_for_the_whole_request():
    """429 退避期间更换签名器与端点：本次请求仍用原身份发往原端点，下一次请求须重新证明。"""
    log = []

    def respond(path, q, n):
        return (200, {}, PROOF) if path == "/api_keys" else (429, {}, {}) if n == 2 else (200, {}, {})

    with http_server(lambda *a: (200, {}, {})) as (other, reached), http_server(respond) as (port, seen):
        c = client(port, signer=signer("me", log))
        c.require_read_only()

        def swap(_):
            c.signer, c.endpoint = signer("rw", log), Endpoint("synthetic", other)

        c.sleep = swap
        c.get("/markets")
        assert [h["KALSHI-ACCESS-KEY"] for *_, h in seen] == ["me"] * 3 and reached == []
        with pytest.raises(RequestRefused):
            c.get("/markets")
    assert reached == [] and {k for k, _ in log} == {"me"}
