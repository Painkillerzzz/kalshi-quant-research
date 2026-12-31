"""进程在每个关键位置被 SIGKILL，另加随机故障序列。"""

import json
import random
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from oms_fakes import NS, intent
from test_oms import UNIT, World

CHILD = Path(__file__).with_name("oms_crash_child.py")


@pytest.mark.parametrize("where,state,external,position", [
    ("in_reservation", None, 0, {}),
    ("before_send", "NOT_SENT", 0, {}),
    ("before_request", "UNKNOWN", 0, {}),
    ("after_accept", "FILLED", 1, {"SYN-A": 1000}),
    ("after_fill_received", "FILLED", 1, {"SYN-A": 1000}),
])
def test_killed_process_recovers_with_at_most_one_order(tmp_path, where, state, external, position):
    child = subprocess.run([sys.executable, str(CHILD), str(tmp_path), where], capture_output=True, text=True)
    assert child.returncode == -signal.SIGKILL, child.stderr
    w = World(tmp_path)
    oms = w.start(sync=False)
    diffs = oms.sync()
    assert diffs == (["unknown:i1"] if state == "UNKNOWN" else [])
    assert ([o.state for o in oms.orders()] == [state]) if state else oms.orders() == []
    assert w.external() == external and w.venue.submits == [] and w.accounts[-1].positions() == position
    assert w.reserved() == (1000 * UNIT if state == "UNKNOWN" else 0)
    oms.close()


def test_restart_with_new_limits_keeps_old_decisions_and_never_resends(tmp_path):
    """G6-OMS-02：未知订单在场时重启，旧决策的摘要不变，新决策引用新摘要，未知订单不重发。"""
    child = subprocess.run([sys.executable, str(CHILD), str(tmp_path), "before_request"], capture_output=True, text=True)
    assert child.returncode == -signal.SIGKILL, child.stderr
    w = World(tmp_path)

    def decisions():
        rows = w.oms.store.db.execute("SELECT intent_id, body FROM oms_events WHERE kind='risk_decision' ORDER BY seq")
        return [(i, json.loads(b)) for i, b in rows]

    def restart(new_intent):
        before = decisions() if w.oms else None
        w.start(sync=False)
        assert before is None or decisions() == before
        w.oms.sync()
        w.oms.tick()
        assert w.oms.submit(intent("i1")).state == "UNKNOWN"  # 同一意图再次提交也只返回原单
        assert w.oms.submit(intent(new_intent)).state == "REFUSED"
        assert w.venue.submits == [] and w.external() == 0 and w.reserved() == 1000 * UNIT
        return w.oms.risk.digest

    same = restart("i2")
    original = decisions()[0]
    assert original[0] == "i1" and original[1]["outcome"] == "approve" and original[1]["risk_digest"] == same
    assert restart("i3") == same
    w.limits["order_e6"] = 1
    new = restart("i4")
    assert new != same and decisions()[0] == original
    assert [(i, d["risk_digest"]) for i, d in decisions()] == [("i1", same), ("i2", same), ("i3", same), ("i4", new)]
    w.oms.close()


@pytest.mark.parametrize("seed", range(25))
def test_random_faults_never_duplicate_or_leak(tmp_path, seed):
    """任意故障、重启、乱序与重复之后：每条意图至多一张外部订单，持仓、现金与对方一致，无残留预留。"""
    rng = random.Random(seed)
    w = World(tmp_path)
    w.limits.update({k: 10**12 for k in w.limits if k != "inflight_orders"})
    w.start()
    delivered = []
    for i in range(60):
        w.now += NS
        v = w.venue
        v.lose_response, v.lose_cancel_response, v.down = (rng.random() < 0.2 for _ in range(3))
        v.lose_request = rng.random() < 0.05
        v.reject = "market_inactive" if rng.random() < 0.1 else None
        v.depth["SYN-A"] = rng.choice([0, 100, 300, 1000])
        match rng.randrange(7):
            case 0 | 1:
                w.oms.submit(intent(f"i{i}", tif=rng.choice(["ioc", "gtc"]), outcome_side=rng.choice(["yes", "no"]), count_e2=rng.choice([100, 500])))
            case 2:
                v.down = False
                if resting := v.open_orders():
                    order = rng.choice(resting)
                    v.trade(order.order_id, rng.choice(range(100, order.remaining_e2 + 1, 100)))
            case 3:
                v.down = False
                delivered = rng.sample(v.fills(), k=len(v.fills()) // 2)
                w.oms.on_fills(delivered + delivered[:2])
            case 4:
                if live := [o for o in w.oms.orders() if o.state in ("OPEN", "PARTIAL", "UNKNOWN")]:
                    w.oms.request_cancel(rng.choice(live).intent.intent_id, "op")
            case 5:
                w.oms.tick()
                w.oms.sync()
            case 6:
                w.start(sync=False)
        assert w.accounts[-1].cash_e6()[0] >= 0
    v.lose_response = v.lose_cancel_response = v.lose_request = v.down = False
    w.oms.halt("end", "test")
    w.now += 6 * NS
    for _ in range(2):
        w.oms.tick()
        w.oms.sync()
    for order in w.oms.orders():
        if order.state == "UNKNOWN":
            assert not v.find_orders(order.intent.intent_id, "SYN-A", 0)
            w.oms.resolve_absent(order.intent.intent_id, "reviewer", "checked", "test")
    assert w.oms.sync() == [] and v.open_orders() == []
    assert len(set(v.submits)) == len(v.submits)
    assert w.accounts[-1].positions() == v.positions() and w.accounts[-1].cash_e6() == v.cash_e6()
    assert all(w.reserved(o.intent.intent_id) == 0 for o in w.oms.orders())
    assert not {"order_mismatch", "fill_conflict", "fill_invalid", "fill_after_close", "duplicate_external_order", "foreign_order", "order_resurfaced"} & set(w.alerts())
    w.oms.close()
