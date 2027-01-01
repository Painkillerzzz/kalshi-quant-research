"""模块契约的类型：各类输出语义分开，信封的状态、时刻与对象由宿主核对。"""

import ast
import dataclasses
from pathlib import Path

import pytest
from modules_synthetic import ENV, T, YES_NO, dist, given, request, subject

from kqr.ledger.types import Intent, MarketRef
from kqr.modules import types as m


def intent(ticker="A-1", event="A", at=T, env=ENV):
    return Intent(env, "i1", "s", MarketRef(ticker, event, "SYN", 0, 100, "binary_1usd"), "yes", 5000, 100, "ioc", at, at + 1, ("x-A",), None)


def envelope(status="ok", payload=None, *, s=None, **kw):
    s = s or subject()
    payload = dist(s, 0.6) if status == "ok" and payload is None else payload
    fields = {"module_id": "syn", "module_version": "1", "config_sha256": "c", "input_sha256": "i", "subject_sha256": s.sha256, "status": status,
              "started_at_ns": T, "finished_at_ns": T + 1, "available_at_ns": T + 2, "reason": None if status == "ok" else "why", "payload": payload}  # fmt: skip
    return m.Envelope(**(fields | kw))


def test_类别票与概率分布是两种类型且互不冒充():
    s = subject()
    vote = m.Choice(s.table_sha256, "yes", {"yes": 2, "no": 1}, 3)
    assert not hasattr(vote, "probabilities") and not hasattr(dist(s, 0.5), "votes")
    with pytest.raises(ValueError, match="distribution"):
        m.check_payload("distribution", vote, s)
    with pytest.raises(ValueError, match="choice"):
        m.check_payload("choice", dist(s, 0.5), s)


@pytest.mark.parametrize("votes,state,planned", [({"yes": 1, "no": 1}, "yes", 2), ({"yes": 1, "no": 2}, "yes", 3), ({"yes": 2}, "yes", 1), ({"yes": 0}, "yes", 1), ({}, "yes", 1)])
def test_并列或不是最高票时不能构造类别结果(votes, state, planned):
    with pytest.raises(ValueError):
        m.Choice(subject().table_sha256, state, votes, planned)


def test_状态表不同即拒绝_同名不同支付也算不同():
    s, other = subject("A"), subject("B")
    with pytest.raises(ValueError, match="状态表"):
        m.check_payload("distribution", dist(other, 0.5), s)
    swapped = dataclasses.replace(s, states=(m.StateDef("yes"), m.StateDef("no", ("A-1",)), m.StateDef("abnormal", abnormal=True)))
    with pytest.raises(ValueError, match="状态表"):
        m.check_payload("distribution", dist(s, 0.5), swapped)
    with pytest.raises(ValueError, match="状态"):
        m.check_payload("distribution", m.Distribution(s.table_sha256, {"yes": 0.4, "no": 0.6}), s)
    with pytest.raises(ValueError, match="状态"):
        m.check_payload("choice", m.Choice(s.table_sha256, "maybe", {"maybe": 1}, 1), s)


@pytest.mark.parametrize("p", [{"yes": 0.7, "no": 0.7}, {"yes": float("nan"), "no": 1.0}, {"yes": -0.1, "no": 1.1}, {}])
def test_概率不合法即拒绝(p):
    with pytest.raises(ValueError):
        m.Distribution("t", p)


@pytest.mark.parametrize(
    "states",
    [
        (m.StateDef("yes", ("A-1",)), m.StateDef("no")),  # 缺异常结算
        (*YES_NO("A-1"), m.StateDef("no2")),  # 支付相同，结果出来后无法判定是哪一个
        YES_NO("B-1"),  # 不是这个事件的市场
        (*YES_NO("A-1"), m.StateDef("yes", ())),
    ],
)
def test_状态表须与市场相符且能由结果判定(states):
    with pytest.raises(ValueError):
        dataclasses.replace(subject(), states=states)


def test_请求须属于同一样本():
    s = subject("A")
    m.check_payload("features", request("A"), s)
    for other in (request("B"), request("A", definition="v2"), request("A", at=T + 1), request("A", env="prod")):
        with pytest.raises(ValueError, match="样本"):
            m.check_payload("features", other, s)


def test_目标仓位不是意图_意图须属于本样本的市场与时刻():
    s = subject()
    target = m.Target((("A-1", 300),))
    m.check_payload("target", target, s)
    with pytest.raises(ValueError, match="intents"):
        m.check_payload("intents", target, s)
    m.check_payload("intents", m.Intents((intent(),)), s)
    for bad in (intent("B-1", "B"), intent(at=T + 1)):
        with pytest.raises(ValueError, match="意图"):
            m.check_payload("intents", m.Intents((bad,)), s)
    with pytest.raises(ValueError, match="市场"):
        m.check_payload("target", m.Target((("B-1", 1),)), s)
    with pytest.raises(ValueError):
        m.Target((("A-1", 1), ("A-1", 2)))
    with pytest.raises(ValueError, match="重复"):
        m.Intents((intent(), intent()))


def test_数值须有单位_联合场景之和为一且事件一致():
    with pytest.raises(ValueError):
        m.Quantity("high", 80.0, "")
    with pytest.raises(ValueError):
        m.Quantity("high", 80.0, "degF", (("0.9", 70.0), ("0.1", 60.0)))
    m.Scenarios((m.Scenario(0.25, (("A", "yes"), ("B", "yes"))), m.Scenario(0.75, (("A", "no"), ("B", "no")))))
    with pytest.raises(ValueError):
        m.Scenarios((m.Scenario(0.5, (("A", "yes"),)), m.Scenario(0.5, (("B", "yes"),))))
    with pytest.raises(ValueError):
        m.Scenarios((m.Scenario(0.5, (("A", "yes"),)),))


@pytest.mark.parametrize(
    "kw",
    [
        {"status": "abstained", "payload": dist(subject(), 0.5)},  # 弃权不得带概率
        {"status": "ok", "reason": "why"},
        {"status": "expired", "reason": None},
        {"status": "unknown"},
        {"finished_at_ns": T - 1},
        {"available_at_ns": T},
    ],
)
def test_信封的状态载荷与时刻须自洽(kw):
    with pytest.raises(ValueError):
        envelope(**({"status": "ok"} | kw))


@pytest.mark.parametrize("status", [s for s in m.STATUSES if s != "ok"])
def test_缺失弃权错误过期预算不足各自独立且都没有数值(status):
    e = envelope(status)
    assert (e.ok, e.payload, e.status) == (False, None, status)


def test_模块不能自行宣布由宿主判定的状态():
    for status in ("expired", "over_budget", "denied", "missing"):
        with pytest.raises(ValueError):
            m.Result(None, status, "why")
    assert m.Result.abstain("tie").status == "abstained" and m.Result.failed("bad").status == "error"


def test_模块不能自报来源与时刻():
    names = {f.name for f in dataclasses.fields(m.Result)}
    assert not names & {"sources", "available_at_ns", "started_at_ns", "finished_at_ns"}


def test_外部输入须在决策时可见():
    s, r = subject(), request()
    assert given(r, s).available_at_ns < T
    with pytest.raises(ValueError, match="决策之后"):
        m.Envelope.given(r, s, evidence_ids=(), sources=("syn",), available_at_ns=T + 1)


def test_摘要区分类型与内容且与字典次序无关():
    assert m.digest({"a": 1}) != m.digest({"a": 1.0}) != m.digest({"a": "1"})
    assert m.digest({"a": None}) != m.digest({})
    assert m.digest({"a": 1, "b": 2}) == m.digest({"b": 2, "a": 1})


def test_模块声明的参数版本端口改变摘要即变():
    base = m.ModuleSpec("x", "1", {"k": "1"}, (m.Port("p", "distribution"),), "choice")
    changed = [dataclasses.replace(base, **kw) for kw in ({"version": "2"}, {"params": {"k": "2"}}, {"output": "distribution"}, {"ready_at_ns": 5}, {"inputs": (m.Port("p", "distribution", many=True),)})]
    assert len({x.sha256 for x in (base, *changed)}) == 6


@pytest.mark.parametrize(
    "kw",
    [
        {"output": "probability"},
        {"capabilities": ("network",)},
        {"capabilities": ("external",)},  # 须写明发给哪一家
        {"provider": "acme"},
        {"capabilities": ("external", "visible_state"), "provider": "acme"},  # 读到的内容绕过了宿主的外发核对
        {"inputs": (m.Port("p", "distribution"), m.Port("p", "choice"))},
        {"output": "quantity"},  # 数值须写明单位
    ],
)
def test_模块声明不合法即拒绝(kw):
    with pytest.raises(ValueError):
        m.ModuleSpec(**({"module_id": "x", "version": "1", "params": {}, "inputs": (), "output": "choice"} | kw))


def test_没有写账户或下单的能力可以申请():
    assert set(m.CAPABILITIES) == {"visible_state", "account_view", "external"}


def test_契约不依赖供应商_数据写入_采集与标签():
    banned = ("anthropic", "openai", "google", "torch", "numpy", "kqr.ingest", "kqr.oms", "kqr.sim", "kqr.research", "kqr.ledger.book", "kqr.ledger.store")
    for f in (Path(m.__file__).parent).glob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names] + [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not [n for n in names if n.startswith(banned)], f.name
        taken = [a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "kqr.models.interface" for a in n.names]
        assert not {"Label", "Target", "TrainingExample", "ModelTrainer"} & set(taken), f.name
