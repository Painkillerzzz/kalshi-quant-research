"""模块契约的类型：各类输出语义分开，信封的状态、时刻与对象由宿主核对。"""

import ast
import dataclasses
from pathlib import Path

import pytest
from modules_synthetic import ENV, T, YES_NO, dist, given, request, subject

from kqr.ledger.types import CancelRequested, Intent, MarketRef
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


@pytest.mark.parametrize("level", ["1.5", "0", "1", "-0.1", "nan", "inf", "high", ""])
def test_名义覆盖率须为零与一之间的有限数(level):
    with pytest.raises(ValueError, match="覆盖率"):
        m.Distribution("t", {"yes": 1.0}, {"A-1": (1.0, 1.0)}, level)


def test_概率区间须包含该市场自己的概率():
    s = subject()
    of = lambda *bounds, **kw: dataclasses.replace(dist(s, 0.6), intervals={"A-1": bounds}, **kw)  # noqa: E731
    m.check_payload("distribution", dist(s, 0.6), s)  # 没有区间也没有声明覆盖率
    m.check_payload("distribution", of(0.5, 0.7, interval_level="0.9"), s)
    m.check_payload("distribution", of(0.6, 0.6), s)
    for bad in (of(0.1, 0.2), of(0.7, 0.8)):
        with pytest.raises(ValueError, match="区间"):
            m.check_payload("distribution", bad, s)
    with pytest.raises(ValueError, match="覆盖率"):  # 声明了覆盖率却没有区间
        dataclasses.replace(dist(s, 0.6), interval_level="0.9")
    with pytest.raises(ValueError, match="分位"):
        m.Quantity("high", 80.0, "degF", (("x", 70.0),))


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
    m.check_payload("intents", m.Intents((intent(),)), s, orders=ENV)
    for bad in (intent("B-1", "B"), intent(at=T + 1), intent(event="B")):  # 末项: 市场属于本样本，事件却写成另一个
        with pytest.raises(ValueError, match="意图"):
            m.check_payload("intents", m.Intents((bad,)), s, orders=ENV)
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
    tables = {"A": "ta", "B": "tb"}
    m.Scenarios((m.Scenario(0.25, (("A", "yes"), ("B", "yes"))), m.Scenario(0.75, (("A", "no"), ("B", "no")))), tables)
    for items, named in [
        ((m.Scenario(0.5, (("A", "yes"),)), m.Scenario(0.5, (("B", "yes"),))), tables),
        ((m.Scenario(0.5, (("A", "yes"),)),), {"A": "ta"}),
        ((m.Scenario(1.0, (("A", "yes"),)),), tables),  # 状态表须与情景覆盖同一组事件
    ]:
        with pytest.raises(ValueError):
            m.Scenarios(items, named)


# ---- 意图与联合情景所属的对象 ----


def slate(*members):
    return m.Subject.slate("slate-1", "SLATE", members or (subject("A"), subject("B")))


def test_新增与撤销意图都须属于宿主指定的委托环境():
    s, cancel = subject(), lambda env: CancelRequested(env, "i0", "e")
    for item in (intent, cancel):
        make = (lambda env, item=item: item(env=env)) if item is intent else item
        m.check_payload("intents", m.Intents((make("replay"),)), s, orders="replay")  # 委托环境可以与行情环境不同
        for other in ("synthetic", "paper", "prod"):
            with pytest.raises(ValueError, match="环境"):
                m.check_payload("intents", m.Intents((make(other),)), s, orders="replay")
    with pytest.raises(ValueError, match="环境"):  # 一项合法不能带入另一项
        m.check_payload("intents", m.Intents((intent(), cancel("paper"))), s, orders=ENV)
    with pytest.raises(ValueError, match="环境"):  # 宿主没有指定即不接受意图
        m.check_payload("intents", m.Intents((intent(),)), s)


def test_组合的意图按成员核对市场与事件():
    s = slate()
    both = m.Intents((intent(), dataclasses.replace(intent("B-1", "B"), intent_id="i2"), CancelRequested(ENV, "i0", "e")))
    m.check_payload("intents", both, s, orders=ENV)
    for bad in (intent("A-1", "B"), intent("A-1", "SLATE"), intent("C-1", "C")):
        with pytest.raises(ValueError, match="意图"):
            m.check_payload("intents", m.Intents((bad,)), s, orders=ENV)


def test_组合对象由成员决定():
    a, b = subject("A"), subject("B")
    s = slate(a, b)
    assert s.tickers == ("A-1", "B-1") and s.environment == ENV and s.decision_time_ns == T
    assert s.sha256 != slate(a, subject("B", definition="v2")).sha256  # 成员换了规则版本即是另一个组合
    for bad in [(), (a, a), (a, subject("B", at=T + 1)), (a, subject("B", env="prod")), (a, slate(b))]:
        with pytest.raises(ValueError):
            m.Subject.slate("slate-1", "SLATE", bad)
    with pytest.raises(ValueError, match="成员"):  # 市场与规则不得与成员不符
        dataclasses.replace(s, tickers=("A-1", "C-1"))


def joint(*members, states=("yes", "no")):
    tables = {x.event_ticker: x.table_sha256 for x in members}
    return m.Scenarios(tuple(m.Scenario(0.5, tuple((e, name) for e in tables)) for name in states), tables)


def test_联合情景绑定成员事件_规则与状态表():
    a, b = subject("A"), subject("B")
    m.check_payload("scenarios", joint(a, b), slate(a, b))
    swapped = dataclasses.replace(b, states=(m.StateDef("yes"), m.StateDef("no", ("B-1",)), m.StateDef("abnormal", abnormal=True)))
    for bad, message in [
        (joint(a, subject("C")), "事件"),  # 整批用错赛事
        (joint(a), "事件"),
        (joint(a, subject("B", definition="v2")), "状态表"),
        (joint(a, swapped), "状态表"),  # 同名不同支付
        (joint(a, b, states=("yes", "maybe")), "状态"),
    ]:
        with pytest.raises(ValueError, match=message):
            m.check_payload("scenarios", bad, slate(a, b))


# ---- 信封的请求绑定与继承 ----


def test_信封绑定它所依据的请求_内层探索标记不得丢失():
    s, r = subject(), request()
    assert given(r, s).requests == (r.digest(),)
    explore = dataclasses.replace(r, exploratory=True)
    e = given(explore, s)
    assert e.exploratory
    with pytest.raises(ValueError, match="探索"):
        dataclasses.replace(e, exploratory=False)
    with pytest.raises(ValueError, match="请求"):
        dataclasses.replace(given(r, s), requests=())
    with pytest.raises(ValueError, match="请求"):
        dataclasses.replace(given(r, s), payload=request(value=2.0))


PLAIN = m.ModuleSpec("x", "1", {}, (), "distribution")


def test_继承规则_写明模型卡_未证实冻结的模型标为探索():
    s, late = subject(), m.Frozen(T + 1, "commit:1")
    assert m.inherited(s, (), dataclasses.replace(PLAIN, card_sha256="c", frozen=m.Frozen(T, "commit:1"))) | {} == {
        "sources": (), "requests": (), "exploratory": False, "strata": {}, "quality_flags": (), "card_sha256": "c"}  # fmt: skip
    for spec in (dataclasses.replace(PLAIN, card_sha256="c"), dataclasses.replace(PLAIN, card_sha256="c", frozen=late), dataclasses.replace(PLAIN, exploratory=True)):
        assert m.inherited(s, (), spec)["exploratory"]


def test_信封的来源_证据与请求不计次序与重复():
    a = envelope(sources=("x", "y"), evidence_ids=("e1", "e2"), requests=("q1", "q2"))
    b = envelope(sources=("y", "x", "y"), evidence_ids=("e2", "e1", "e1"), requests=("q2", "q1", "q2"))
    assert a == b and a.sha256 == b.sha256


def received(name, e, s=None):
    return m.Received(name, s or subject(), e)


def test_继承规则_来源与请求取并集_标记取并集_分层不一致记为混合():
    s, r, other = subject(), request(), request(value=2.0)
    a = envelope(sources=("x",), requests=(r.digest(),), strata={"phase": "before", "slot": "1"}, quality_flags=("late",))
    b = envelope(sources=("y",), requests=(other.digest(),), strata={"phase": "during", "slot": "1"}, quality_flags=("edge", "late"), exploratory=True)
    got = m.inherited(s, (received("a", a), received("b", b)), PLAIN)
    assert got == {"sources": ("x", "y"), "requests": tuple(sorted((r.digest(), other.digest()))), "exploratory": True,
                   "strata": {"phase": "mixed", "slot": "1"}, "quality_flags": ("late", "edge"), "card_sha256": None}  # fmt: skip
    own = m.Result.ok(dist(s, 0.5), strata={"phase": "after"}, quality_flags=("own",))
    got = m.inherited(s, (received("a", a), received("b", b)), PLAIN, own)
    assert got["strata"] == {"phase": "after", "slot": "1"} and got["quality_flags"] == ("late", "edge", "own")


def test_继承规则_无效上游仍带来源与请求_其他事件的分层不并入():
    s, o = subject("A"), subject("B")
    bad = envelope("error", sources=("x",), requests=("q",), strata={"phase": "before"}, quality_flags=("late",))
    far = envelope(s=o, sources=("y",), strata={"phase": "during"}, quality_flags=("edge",))
    got = m.inherited(s, (received("a", bad), received("b", far, o)), PLAIN)
    assert (got["sources"], got["requests"], got["strata"], got["quality_flags"]) == (("x", "y"), ("q",), {}, ("edge",))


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
    changed = [dataclasses.replace(base, **kw) for kw in ({"version": "2"}, {"params": {"k": "2"}}, {"output": "distribution"}, {"frozen": m.Frozen(5, "commit:1")}, {"inputs": (m.Port("p", "distribution", many=True),)})]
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
        {"fit_time_ns": 6, "frozen": m.Frozen(5, "commit:1")},  # 冻结早于所用信息的截止
    ],
)
def test_模块声明不合法即拒绝(kw):
    with pytest.raises(ValueError):
        m.ModuleSpec(**({"module_id": "x", "version": "1", "params": {}, "inputs": (), "output": "choice"} | kw))


def test_冻结时刻须写明依据_只有拟合过的模块才需要():
    with pytest.raises(ValueError):
        m.Frozen(5, "")
    assert PLAIN.frozen_by(T)  # 没有拟合也没有大件，声明里就是全部设定
    for kw in ({"fit_time_ns": 1}, {"card_sha256": "c"}, {"artifact_sha256": "a"}, {"capabilities": ("external",), "provider": "acme"}):
        spec = dataclasses.replace(PLAIN, **kw)
        assert not spec.frozen_by(T)
        assert dataclasses.replace(spec, frozen=m.Frozen(T, "commit:1")).frozen_by(T)
        assert not dataclasses.replace(spec, frozen=m.Frozen(T + 1, "commit:1")).frozen_by(T)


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
        assert {n for n in names if n.startswith("kqr.data")} <= {"kqr.data.types"}, f.name  # 只用切片类型，不碰标签与读写实现
