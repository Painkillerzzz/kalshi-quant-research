"""长期部分降级。时间是虚拟的：没有可做的事就直接跳到下一个定时点，两千次重试（约两周）在几秒内走完。"""

import asyncio
import json
import selectors

import pytest
from helpers import delta, snapshot

from kqr.ingest.segments import SegmentReader, SegmentStore
from kqr.ingest.ws import MAX_DEGRADED_RETRY_S, Recorder

A, B, ROUNDS, STEP = "SYN-A", "SYN-B", 2000, 100.0


class VirtualLoop(asyncio.SelectorEventLoop):
    def __init__(self):
        self.now, real = 0.0, selectors.DefaultSelector()
        super().__init__(real)
        select = real.select

        def jump(timeout=None):
            assert timeout is not None, "没有定时任务却在等待"
            self.now += timeout
            return select(0)

        real.select = jump

    def time(self):
        return self.now


class Server:
    """进程内的一条连接。answer(命令, 第几次) 给出对成交订阅或缺失市场快照请求的回应。"""

    def __init__(self, answer, *, missing=False, listed=None):
        self.answer, self.missing, self.listed = answer, missing, listed
        self.out, self.seq, self.asked, self.deltas = asyncio.Queue(), 0, [], 0

    def push(self, build, *args):
        self.seq += 1
        self.out.put_nowait(json.dumps(build(self.seq, *args)))

    async def recv(self):
        return await self.out.get()

    async def send(self, text):
        c = json.loads(text)
        channel = c["params"].get("channels", [None])[0]
        if c["cmd"] == "list_subscriptions":
            return self.out.put_nowait(json.dumps({"id": c["id"], "type": "ok", "msg": self.listed(len(self.asked))}))
        if channel == "orderbook_delta" or channel == "market_lifecycle_v2" or channel and self.missing:
            sid = {"orderbook_delta": 1, "market_lifecycle_v2": 9, "trade": 7}[channel]
            self.out.put_nowait(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": channel, "sid": sid}}))
            if channel == "orderbook_delta":
                self.push(snapshot, A)
                if not self.missing:
                    self.push(snapshot, B)
            return
        self.asked.append(asyncio.get_running_loop().time())
        for reply in self.answer(c["id"], len(self.asked)):
            self.push(*reply) if isinstance(reply, tuple) else self.out.put_nowait(json.dumps(reply))
        self.push(delta, A)  # 健康市场照常有增量
        self.deltas += 1


def run(root, server, done):
    """录到 done(录制器, 服务器) 成立，再多走一小时。返回全部记录与实际的服务器。"""

    async def go():
        srv, loop = server(), asyncio.get_running_loop()
        with SegmentStore(root, environment="synthetic") as store:
            r = Recorder(store, [A, B], port=1, subscription_id="a", flush_interval_s=STEP, snapshot_interval_s=1e12, clock=lambda: int(loop.time() * 10**9) + 1)
            task = asyncio.ensure_future(r._session(srv))
            while not done(r, srv) and not task.done():
                await asyncio.sleep(STEP)
            await asyncio.sleep(3600)
            assert not task.done(), task
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return srv

    with asyncio.Runner(loop_factory=VirtualLoop) as runner:
        srv = runner.run(go())
    return list(SegmentReader(root).records()), srv


def told(rows, capsys):
    events = [r["event"] for r in rows if r["kind"] == "ws_event"]
    return events, [json.loads(x)["alert"] for x in capsys.readouterr().err.splitlines()]


@pytest.mark.parametrize("what", ["channel", "market"])
def test_g1_57_two_thousand_retries_stay_bounded_and_recover_once(tmp_path, capsys, what):
    """辅助频道一直被拒，或一个市场一直没有快照：间隔始终不超过上限，盘口照常落盘，恢复只报一次。"""

    def answer(i, n):
        if n <= ROUNDS:
            return [{"id": i, "type": "error", "msg": {"code": 1}}] if what == "channel" else []
        return [{"id": i, "type": "subscribed", "msg": {"channel": "trade", "sid": 7}}] if what == "channel" else [(snapshot, B)]

    rows, srv = run(tmp_path / "d", lambda: Server(answer, missing=what == "market"), lambda r, s: len(s.asked) > ROUNDS)
    gaps = [b - a for a, b in zip(srv.asked, srv.asked[1:])]
    assert len(srv.asked) == ROUNDS + 1 and max(gaps) <= MAX_DEGRADED_RETRY_S + STEP and min(gaps[10:]) >= MAX_DEGRADED_RETRY_S
    frames = [json.loads(r["raw"])["type"] for r in rows if r["kind"] == "ws_frame"]
    assert frames.count("orderbook_delta") == srv.deltas == ROUNDS + 1 and sum(r["kind"] == "ws_open" for r in rows) == 1
    events, alerts = told(rows, capsys)
    back = "channel_recovered" if what == "channel" else "snapshot_recovered"
    assert events.count(back) == 1 and events[-1] == back
    assert alerts == ["channel_degraded" if what == "channel" else "markets_degraded", back]


@pytest.mark.parametrize("path", ["ok", "列表"])
@pytest.mark.parametrize("taken", [1, 9], ids=["同盘口", "同生命周期"])
def test_g1_54_conflicting_sid_recovers_once_it_is_distinct(tmp_path, capsys, path, taken):
    """首次确认丢失后，ok 或订阅列表给出别的频道的标识：保持降级；之后给出不同的标识才恢复，且只报一次。"""
    sid = lambda n: taken if n < 5 else 7  # noqa: E731

    def answer(i, n):
        if n == 1:
            return []
        if path == "ok" and sid(n) == 1:  # 自称属于盘口订阅的回应占用盘口的序号，否则盘口会另因断号重取快照
            return [(lambda seq: {"id": i, "type": "ok", "sid": 1, "seq": seq},)]
        return [{"id": i, "type": "ok"} | ({"sid": sid(n)} if path == "ok" else {})]

    def listed(n):
        return [{"channel": "orderbook_delta", "sid": 1}, {"channel": "market_lifecycle_v2", "sid": 9}, {"channel": "trade", "sid": sid(n)}]

    rows, srv = run(tmp_path / "d", lambda: Server(answer, listed=listed), lambda r, s: len(s.asked) >= 5)
    events, alerts = told(rows, capsys)
    assert len(srv.asked) == 5 and events == ["channel_degraded"] * 4 + ["channel_recovered"] and alerts == ["channel_degraded", "channel_recovered"]
    assert sum(r["kind"] == "ws_open" for r in rows) == 1
