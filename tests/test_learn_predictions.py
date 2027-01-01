from dataclasses import replace

import pytest
from learn_samples import BOTH, H, HAVE, S, T0, TABLE, ids, needs, piece, step

from kqr.data.types import UniverseRow
from kqr.models.interface import Abstention, MarketTerms

pytestmark = needs("numpy")
if HAVE["numpy"]:
    import numpy as np

    from kqr.learn.artifact import Artifact
    from kqr.learn.predictions import Base, Trained, abstain, check, prediction, rows, stack
    from kqr.learn.training import Scope, Split

NOW = T0 + 99 * H


def made_from(row):
    return {k: row[k] for k in ("scope_sha256", "snapshot_id", "feature_version")}


def artifact(**kw):
    base = dict(
        model_id="unit-linear", output="settlement", states=("yes", "no"), unit="", feature_version=TABLE.feature_version, fold=0, cutoff_ns=T0, scope_sha256="f" * 64, training_digest="t" * 64,
        training_samples=3, snapshot_id="snap", seed=7, config={"l2": 0.001}, arrays={"w": np.arange(4.0).reshape(2, 2)}, code="abc", environment={"numpy": "x"},
        ready_at_ns=T0, exploratory=False,
    )  # fmt: skip
    row = base | kw
    return Artifact(**{"preps": {"static": made_from(row)}} | row)


def terms(i):
    return (MarketTerms(f"M{i}", "d", "greater", "1", None, "usd", T0 + 200 * H, "terms:1", "V1", T0 - S),)


def sample(i, **kw):
    return piece(i, terms=terms(i), **kw)


def outcomes(s):
    return (("yes", (s.terms[0].ticker,)), ("no", ()))


def listed(s):
    return UniverseRow(s.sample, "KX", (s.group_id.replace("g", "E"),), tuple(m.ticker for m in s.terms), s.group_id, ("index",))


def ask(s, features=TABLE):
    return s.request(listed(s), features)


def made(n=2, p=0.7, model=None, **kw):
    samples = [sample(i) for i in range(n)]
    a = model or artifact()
    return samples, rows(samples, a, outcomes, [ask(s) for s in samples], np.tile([p, 1 - p], (n, 1)), now_ns=NOW, **kw)


def registered(a, **kw):
    """外部模型的登记，由我方按发出的数据与冻结的输出定义填写。"""
    return Trained(a.model_id, a.version, a.fold, a.cutoff_ns, a.scope_sha256, a.snapshot_id, a.feature_version, a.output, a.states, a.unit, **kw)


def checked(given, samples, **kw):
    base = dict(output="settlement", outcomes=outcomes, now_ns=NOW, universe=[listed(s) for s in samples], requests=[ask(s) for s in samples], features=TABLE, model=artifact())
    return check(given, samples, **base | kw)


# ---- 训练产物 ----


def test_artifact_round_trips_and_version_covers_weights(tmp_path):
    a = artifact()
    a.save(tmp_path / "m")
    b = Artifact.load(tmp_path / "m")
    assert b.version == a.version and (b.arrays["w"] == a.arrays["w"]).all() and b.card() == a.card() and b.states == a.states
    assert artifact(arrays={"w": np.zeros((2, 2))}).version != a.version != artifact(seed=8).version
    assert artifact(ready_at_ns=T0 + 1).version == a.version
    with pytest.raises(FileExistsError):
        a.save(tmp_path / "m")


@pytest.mark.parametrize("what", ["weights", "meta", "ready"])
def test_artifact_detects_any_change(tmp_path, what):
    artifact().save(tmp_path / "m")
    path = tmp_path / "m/model.json"
    if what == "weights":
        np.savez(tmp_path / "m/arrays.npz", w=np.zeros((2, 2)))
    else:
        path.write_text(path.read_text().replace(*(('"seed": 7', '"seed": 8') if what == "meta" else (f'"ready_at_ns": {T0}', f'"ready_at_ns": {T0 + 5}'))))
    with pytest.raises(ValueError, match="摘要"):
        Artifact.load(tmp_path / "m")


def test_artifact_refuses_objects_and_impossible_times():
    with pytest.raises(ValueError, match="数组"):
        artifact(arrays={"w": np.array([{}], dtype=object)})
    with pytest.raises(ValueError, match="截止"):
        artifact(ready_at_ns=T0 - 1)


def test_artifact_refuses_preprocessors_fitted_on_another_scope():
    good = made_from(vars(artifact()))
    for change in ({"scope_sha256": "b" * 64}, {"snapshot_id": "revised"}, {"feature_version": "old"}):  # 名单相同而快照不同，也不是同一份数据
        for preps in ({"static": good | change}, {"static": good, "series": good | change}):
            with pytest.raises(ValueError, match="训练范围"):
                artifact(preps=preps)
    for gone in good:
        with pytest.raises(ValueError, match="训练范围"):
            artifact(preps={"static": {k: v for k, v in good.items() if k != gone}})


# ---- 写回 ----


def test_rows_carry_keys_states_and_model_identity():
    samples, (r, _) = made()
    s = samples[0]
    assert (r.sample_id, r.group_id, r.decision_time_ns, r.snapshot_id) == (s.sample.sample_id, "g0", T0, "snap")
    assert [(x.name, x.probability, x.yes_markets) for x in r.states] == [("yes", 0.7, ("M0",)), ("no", pytest.approx(0.3), ()), ("abnormal", 0.0, ())]
    assert r.event_ticker == "E0" and r.model_version == artifact().version and r.train_cutoff_ns == T0 and r.mode == "offline" and not r.usable_at(NOW)


def test_out_of_fold_and_forward_rows():
    assert made(mode="out_of_fold")[1][0].fold == 0
    samples = [sample(0)]
    (r,) = rows(samples, artifact(), outcomes, [ask(sample(0))], np.array([[0.5, 0.5]]), now_ns=T0 + S, mode="forward")
    assert r.available_at_ns == T0 + S
    with pytest.raises(ValueError, match="就绪"):
        rows(samples, artifact(ready_at_ns=T0 + 1), outcomes, [ask(sample(0))], np.array([[0.5, 0.5]]), now_ns=T0 + S, mode="forward")


def test_wrong_shape_direction_or_version_is_refused():
    samples = [sample(0)]
    with pytest.raises(ValueError, match="形状"):
        rows(samples, artifact(), outcomes, [ask(sample(0))], np.array([[0.5, 0.3, 0.2]]), now_ns=NOW)
    with pytest.raises(ValueError, match="状态"):
        rows(samples, artifact(states=("no", "yes")), outcomes, [ask(sample(0))], np.array([[0.5, 0.5]]), now_ns=NOW)
    with pytest.raises(ValueError, match="特征版本"):
        rows(samples, artifact(feature_version="x"), outcomes, [ask(sample(0))], np.array([[0.5, 0.5]]), now_ns=NOW)
    with pytest.raises(ValueError):
        rows(samples, artifact(), outcomes, [ask(sample(0))], np.array([[np.nan, 0.5]]), now_ns=NOW)


def test_value_and_quantiles():
    a = artifact(output="daily_high", states=(), unit="degF")
    (r,) = rows([sample(0)], a, None, [ask(sample(0))], np.array([71.5]), now_ns=NOW, quantiles=(("0.1", "0.9"), np.array([[60.0, 80.0]])))
    assert (r.value, r.unit, r.quantiles) == (71.5, "degF", (("0.1", 60.0), ("0.9", 80.0)))
    (q,) = rows([sample(0)], a, None, [ask(sample(0))], None, now_ns=NOW, quantiles=(("0.5",), np.array([[60.0]])))
    assert q.value is None


# ---- 外部预测入库 ----


@pytest.mark.parametrize(
    "change, message",
    [
        ({"sample_id": "zzz"}, "样本键"),
        ({"decision_time_ns": T0 + 5}, "不符"),
        ({"group_id": "other"}, "不符"),
        ({"event_ticker": "E9"}, "事件"),
        ({"feature_version": "old"}, "不符"),
        ({"snapshot_id": "old"}, "不符"),
        ({"output": "daily_high"}, "目标"),
        ({"request_digest": "other"}, "请求"),
        ({"train_cutoff_ns": None}, "训练截止"),
        ({"generated_at_ns": NOW + 1}, "生成时间"),
        ({"generated_at_ns": T0 - 1}, "生成时间"),
    ],
)
def test_import_rejects_mismatched_rows(change, message):
    samples, (r, q) = made()
    with pytest.raises(ValueError, match=message):
        checked([replace(r, **change), q], samples)


def test_import_rejects_reversed_direction():
    samples, (r, q) = made()
    yes, no, odd = r.states
    flipped = (replace(yes, yes_markets=()), replace(no, yes_markets=("M0",)), odd)
    for states in (flipped, (no, yes, odd)):
        with pytest.raises(ValueError, match="方向"):
            checked([replace(r, states=states), q], samples)


def test_import_rejects_duplicates_and_mixed_models_and_fills_gaps():
    samples, (r, q) = made()
    with pytest.raises(ValueError, match="重复"):
        checked([r, r], samples)
    with pytest.raises(ValueError, match="一个模型"):
        checked([r, replace(q, model_version="other")], samples)
    got = checked([q], samples)
    assert [x.sample_id for x in got] == list(ids(samples)) and got[0].abstained == "not_provided" and got[0].event_ticker == "E0" and not got[0].states and got[1] == q
    for s, x in zip(samples, got, strict=True):
        x.check(s, listed(s), ask(s), TABLE)


def test_import_checks_intervals_and_the_listed_markets():
    samples, (r, q) = made()
    good = replace(r, intervals=(("M0", 0.6, 0.8),), interval_level="0.9")
    assert checked([good, q], samples)[0] == good
    with pytest.raises(ValueError):
        checked([replace(r, intervals=(("M9", 0.0, 1.0),), interval_level="0.9"), q], samples)
    short = replace(listed(samples[0]), tickers=("M0", "M7"))  # 全集里还有一个市场没有条款
    with pytest.raises(ValueError, match="全部市场"):
        checked([r, q], samples, universe=[short, listed(samples[1])])


def test_each_event_of_a_sample_is_predicted_and_imported_separately():
    other = MarketTerms("N0", "d", "greater", "1", None, "usd", T0 + 200 * H, "terms:1", "V1", T0 - S)
    s = piece(0, terms=(*terms(0), other))
    row = UniverseRow(s.sample, "KX", ("E0", "F0"), ("M0", "N0"), s.group_id, ("index",), ticker_events=("E0", "F0"))
    got = {}
    for event, market in (("E0", "M0"), ("F0", "N0")):
        q, states = s.request(row, TABLE, event_ticker=event), lambda s, m=market: (("yes", (m,)), ("no", ()))
        given = rows([s], artifact(), states, [q], np.array([[0.7, 0.3]]), now_ns=NOW, mode="out_of_fold")
        assert checked(given, [s], outcomes=states, universe=[row], requests=[q]) == given and given[0].event_ticker == event
        got[event] = given
        if event == "F0":
            with pytest.raises(ValueError, match="事件"):
                checked(got["E0"], [s], outcomes=states, universe=[row], requests=[q])
    assert got["E0"][0].key != got["F0"][0].key
    groups = {s.sample.sample_id: s.group_id, "old": "g"}
    split = Split(Scope(0, T0, frozenset(["old"])), frozenset([s.sample.sample_id]), groups)
    base = Base(got["F0"], [s.request(row, TABLE, event_ticker="E0")], "settlement", ("yes", "no"), lambda s: (("yes", ("M0",)), ("no", ())), None)
    with pytest.raises(ValueError, match="事件"):
        stack([base], [s], universe=[row], features=TABLE, splits=[split])


def test_exploratory_models_only_serve_exploratory_samples():
    model = artifact(exploratory=True)
    with pytest.raises(ValueError, match="探索"):
        made(model=model)
    samples = [sample(0, exploratory=True)]
    (r,) = rows(samples, model, outcomes, [ask(samples[0])], np.array([[0.7, 0.3]]), now_ns=NOW)
    r.check(samples[0], listed(samples[0]), ask(samples[0]), TABLE)


# ---- 二级模型 ----

CUT = T0 - S
SAMPLES = 4
HELD = ((0, 1), (2, 3))  # 两折各自的测试样本


def oof(features=TABLE, **kw):
    """两折的模型各自只预测自己的测试段。返回样本、切分与一列基模型。"""
    samples = [sample(i) for i in range(SAMPLES)]
    past = [piece(-9 - i) for i in range(2)]
    groups = {s.sample.sample_id: s.group_id for s in (*samples, *past)}
    splits = [Split(Scope(k, CUT + k, frozenset(ids(past[: k + 1]))), frozenset(samples[i].sample.sample_id for i in held), groups) for k, held in enumerate(HELD)]
    models = {k: artifact(fold=k, cutoff_ns=x.scope.cutoff_ns, scope_sha256=x.scope.digest(), **kw) for k, x in enumerate(splits)}
    given = [r for k, held in enumerate(HELD) for r in rows([samples[i] for i in held], models[k], outcomes, [ask(samples[i]) for i in held], np.array([[0.1 * (i + 1), 1 - 0.1 * (i + 1)] for i in held]), now_ns=NOW, mode="out_of_fold")]
    return samples, splits, Base(given, [ask(s) for s in samples], "settlement", ("yes", "no"), outcomes, models)


def stacked(samples, splits, *bases, **kw):
    return stack(bases, samples, **dict(universe=[listed(s) for s in samples], features=TABLE, splits=splits) | kw)


def test_stacking_joins_folds_by_sample():
    samples, splits, base = oof()
    x = stacked(samples, splits, base, replace(base, rows=base.rows[::-1]))
    assert x.shape == (4, 4) and np.allclose(x[:, 0], [0.1, 0.2, 0.3, 0.4]) and (x[:, :2] == x[:, 2:]).all()


@pytest.mark.parametrize(
    "other, message",
    [
        (lambda s: replace(s, snapshot_id="revised"), "不符"),
        (lambda s: replace(s, feature_version="v2"), "不符"),
        (lambda s: replace(s, group_id=s.group_id + "x"), "不符"),
        (lambda s: replace(s, exploratory=True), "不符"),
    ],
)
def test_stacking_refuses_rows_made_from_another_slice_of_the_same_sample(other, message):
    """快照、特征版本、分组与探索标记都不在样本键里，样本键相同不等于输入相同。"""
    samples, splits, base = oof()
    s = other(samples[0])
    r = replace(base.rows[0], snapshot_id=s.snapshot_id, feature_version=s.feature_version, group_id=s.group_id, exploratory=s.exploratory)
    assert r.sample_id == samples[0].sample.sample_id
    with pytest.raises(ValueError, match=message):
        stacked(samples, splits, base, replace(base, rows=[r, *base.rows[1:]], artifacts=None))


def test_stacking_refuses_a_legitimate_row_from_a_revised_snapshot():
    samples, splits, base = oof()
    revised = replace(sample(0, gap=999), snapshot_id="revised")
    (r,) = rows([revised], artifact(fold=0, cutoff_ns=CUT, snapshot_id="revised"), outcomes, [ask(revised)], np.array([[0.9, 0.1]]), now_ns=NOW, mode="out_of_fold")
    r.check(revised, listed(revised), ask(revised), TABLE)  # 单看它自己是合法的
    with pytest.raises(ValueError, match="不符"):
        stacked(samples, splits, replace(base, rows=[r, *base.rows[1:]], artifacts=None))
    hidden = replace(r, snapshot_id="snap")  # 即使改写快照名，请求摘要仍不同
    with pytest.raises(ValueError, match="请求"):
        stacked(samples, splits, replace(base, rows=[hidden, *base.rows[1:]], artifacts=None))


def test_stacking_keeps_the_frozen_column_order():
    samples, splits, base = oof()
    r = base.rows[1]
    yes, no, odd = r.states
    for bad in (replace(r, states=(no, yes, odd)), replace(r, states=(replace(yes, yes_markets=()), replace(no, yes_markets=yes.yes_markets), odd)), replace(r, output="daily_high")):
        with pytest.raises(ValueError, match="次序|目标"):
            stacked(samples, splits, replace(base, rows=[base.rows[0], bad, *base.rows[2:]]))
    with pytest.raises(ValueError, match="次序"):
        stacked(samples, splits, replace(base, columns=("no", "yes")))


def test_abstentions_keep_their_columns():
    samples, splits, base = oof()
    none = replace(base, rows=[abstain(r, "late") for r in base.rows])
    x = stacked(samples, splits, none, base)
    assert x.shape == (4, 4) and np.isnan(x[:, :2]).all() and not np.isnan(x[:, 2:]).any()
    late = check(base.rows[:1], samples[:2], output="settlement", outcomes=outcomes, now_ns=NOW, universe=[listed(s) for s in samples[:2]], requests=[ask(s) for s in samples[:2]], features=TABLE, model=base.artifacts[0])
    assert np.isnan(stacked(samples, splits, replace(base, rows=[*late, *base.rows[2:]]))[1]).all()  # 外部漏答，由入库补成弃权


def test_numeric_columns_are_frozen_too():
    samples, splits, _ = oof()
    models = {k: artifact(fold=k, cutoff_ns=x.scope.cutoff_ns, scope_sha256=x.scope.digest(), output="daily_high", states=(), unit="degF") for k, x in enumerate(splits)}
    given = [r for k, held in enumerate(HELD) for r in rows([samples[i] for i in held], models[k], None, [ask(samples[i]) for i in held], np.array([70.0, 71.0]), now_ns=NOW, mode="out_of_fold", quantiles=(("0.1", "0.9"), np.array([[60.0, 80.0]] * 2)))]
    base = Base(given, [ask(s) for s in samples], "daily_high", ("value", "0.1", "0.9"), None, models, unit="degF")
    assert stacked(samples, splits, base)[3].tolist() == [71.0, 60.0, 80.0]
    for change in ({"columns": ("value",)}, {"columns": ("0.1", "0.9")}, {"unit": "degC"}):
        with pytest.raises(ValueError, match="列|单位"):
            stacked(samples, splits, replace(base, **change))


def test_stacking_checks_folds_against_the_frozen_split():
    samples, splits, base = oof()
    first, rest = base.rows[0], base.rows[1:]
    for bad, message in (
        (replace(first, fold=1, train_cutoff_ns=CUT + 1, model_version=base.rows[2].model_version), "测试段"),
        (replace(first, fold=7), "折号"),
        (replace(first, train_cutoff_ns=CUT - 5), "截止"),
        (replace(first, model_version="other"), "模型"),
        (replace(first, mode="offline", fold=None), "折外"),
    ):
        with pytest.raises(ValueError, match=message):
            stacked(samples, splits, replace(base, rows=[bad, *rest]))
    with pytest.raises(ValueError, match="样本键"):
        stacked(samples, splits, replace(base, rows=rest))
    with pytest.raises(ValueError, match="样本键"):
        stacked(samples, splits, replace(base, rows=[first, *base.rows]))


def test_stacking_checks_what_the_model_was_trained_on():
    samples, splits, base = oof()
    for change, message in (({"scope_sha256": "0" * 64}, "训练名单"), ({"snapshot_id": "revised"}, "快照")):
        models = {k: replace(a, **change, preps={"static": made_from(vars(a) | change)}) for k, a in base.artifacts.items()}
        given = [replace(r, model_version=models[r.fold].version) for r in base.rows]
        with pytest.raises(ValueError, match=message):
            stacked(samples, splits, replace(base, rows=given, artifacts=models))
    given = [replace(base.rows[0], model_version="other"), *base.rows[1:]]
    with pytest.raises(ValueError, match="模型"):  # 同一折只许登记的那个版本
        stacked(samples, splits, replace(base, rows=given))


def test_external_models_need_a_training_record_unless_exploratory():
    samples, splits, base = oof()
    bare = replace(base, artifacts=None)
    with pytest.raises(ValueError, match="训练登记"):
        stacked(samples, splits, bare)
    record = {k: registered(a, exploratory=False, basis="按发出的训练数据登记") for k, a in base.artifacts.items()}
    assert stacked(samples, splits, replace(base, artifacts=record)).shape == (4, 2)
    leaked = Scope(1, CUT + 1, splits[1].scope.ids | splits[1].held)  # 行内声明全对，训练时却混入了第 1 折的测试样本
    with pytest.raises(ValueError, match="训练名单"):
        stacked(samples, splits, replace(base, artifacts=record | {1: replace(record[1], scope_sha256=leaked.digest())}))
    loose = [replace(s, exploratory=True) for s in samples]
    given = [replace(r, exploratory=True, request_digest=ask(s).digest()) for s, r in zip(loose, base.rows, strict=True)]
    assert stacked(loose, splits, replace(bare, rows=given, requests=[ask(s) for s in loose])).shape == (4, 2)


def test_base_models_must_predict_the_same_event_of_a_sample():
    """两个基模型各给一个事件，各自都合法，横拼到一行却是两回事。"""
    s = piece(0, terms=(*terms(0), MarketTerms("N0", "d", "greater", "1", None, "usd", T0 + 200 * H, "terms:1", "V1", T0 - S)))
    row = UniverseRow(s.sample, "KX", ("E0", "F0"), ("M0", "N0"), s.group_id, ("index",), ticker_events=("E0", "F0"))
    split = Split(Scope(0, T0, frozenset(["old"])), frozenset([s.sample.sample_id]), {s.sample.sample_id: s.group_id, "old": "g"})

    def base(event, names=None, absent=False):
        q = s.request(row, TABLE, names, event_ticker=event)
        a = artifact(output="final", states=(), unit="usd", scope_sha256=split.scope.digest())
        given = rows([s], a, None, [q], np.array([70.0]), now_ns=NOW, mode="out_of_fold")
        return Base([abstain(r, "late") for r in given] if absent else given, [q], "final", ("value",), None, {0: a}, unit="usd")

    joined = lambda *bases: stack(bases, [s], universe=[row], features=TABLE, splits=[split])  # noqa: E731
    for other in (base("F0"), base("F0", absent=True)):
        for pair in ((base("E0"), other), (other, base("E0"))):
            with pytest.raises(ValueError, match="同一事件"):
                joined(*pair)
    narrow = base("E0", ["gap"])  # 同一事件、不同特征子集，请求摘要不同也可以横拼
    assert narrow.requests[0].digest() != base("E0").requests[0].digest() and joined(base("E0"), narrow).tolist() == [[70.0, 70.0]]


def test_exploratory_or_unknown_training_cannot_serve_formal_samples():
    """绕开 rows，直接提交宣称正式的行。"""
    samples, splits, base = oof()
    marked = {k: replace(a, exploratory=True) for k, a in base.artifacts.items()}
    given = [replace(r, model_version=marked[r.fold].version) for r in base.rows]
    record = {k: registered(a) for k, a in marked.items()}  # 用途未登记
    for models in (marked, record, {k: replace(a, exploratory=True, basis="含推定时刻的数据") for k, a in record.items()}):
        with pytest.raises(ValueError, match="探索"):
            stacked(samples, splits, replace(base, rows=given, artifacts=models))
        with pytest.raises(ValueError, match="探索"):
            checked(given[:2], samples[:2], model=models[0])
    with pytest.raises(ValueError, match="登记"):
        checked(given[:2], samples[:2], model=None)
    with pytest.raises(ValueError, match="依据"):
        replace(record[0], exploratory=False)
    loose = [replace(s, exploratory=True) for s in samples]
    given = [replace(r, exploratory=True, request_digest=ask(s).digest()) for s, r in zip(loose, given, strict=True)]
    for models in (marked, record):
        assert stacked(loose, splits, replace(base, rows=given, requests=[ask(s) for s in loose], artifacts=models)).shape == (4, 2)
        assert checked(given[:2], loose[:2], model=models[0]) == given[:2]


def test_import_checks_the_fold_against_the_registered_model():
    samples, splits, base = oof()
    first, second = base.rows[:2]
    for model in (base.artifacts[0], registered(base.artifacts[0], exploratory=False, basis="按发出的训练数据登记")):
        assert checked([first, second], samples[:2], model=model) == [first, second]
        with pytest.raises(ValueError, match="折"):
            checked([replace(first, fold=1), second], samples[:2], model=model)
        assert checked([second], samples[:2], model=model)[0].fold is None  # 系统补的缺答行没有折号
        late = [replace(r, mode="offline", fold=None) for r in (first, second)]
        assert checked(late, samples[:2], model=model) == late


def test_generation_cannot_precede_the_training_cutoff():
    """自报更早的就绪时刻不能代替截止检查。"""
    samples, (r, q) = made()
    with pytest.raises(ValueError, match="生成时间"):
        checked([replace(r, model_ready_at_ns=T0 - 9, generated_at_ns=T0 - 5), q], samples)


def test_import_checks_the_registered_model():
    samples, given = made()
    for change in ({"model_id": "other"}, {"seed": 8}, {"cutoff_ns": T0 - 1}):
        with pytest.raises(ValueError, match="登记"):
            checked(given, samples, model=artifact(**change))


def test_forward_rows_are_bound_to_the_registered_ready_time():
    """版本不含完成时刻，训练截止早也不说明当时已训练完。"""
    s = sample(0)
    on_time, late = artifact(), artifact(ready_at_ns=T0 + 1)
    assert on_time.version == late.version
    given = rows([s], on_time, outcomes, [ask(s)], np.array([[0.5, 0.5]]), now_ns=T0 + S, mode="forward")  # 行自报 T0 就绪
    assert checked(given, [s], model=on_time) == given
    with pytest.raises(ValueError, match="就绪"):
        checked(given, [s], model=late)
    formal = dict(exploratory=False, basis="按发出的训练数据登记")
    assert checked(given, [s], model=registered(on_time, ready_at_ns=T0, **formal)) == given
    for model in (registered(on_time, **formal), registered(on_time, ready_at_ns=T0 + 1, **formal)):
        with pytest.raises(ValueError, match="就绪"):
            checked(given, [s], model=model)
    with pytest.raises(ValueError, match="依据"):
        registered(on_time, ready_at_ns=T0)
    with pytest.raises(ValueError, match="截止"):
        registered(on_time, ready_at_ns=T0 - 1, **formal)
    for mode in ("offline", "out_of_fold"):  # 事后预测，以及同一版本在别的时间重训，都不受影响
        later = rows([s], on_time, outcomes, [ask(s)], np.array([[0.5, 0.5]]), now_ns=NOW, mode=mode)
        assert checked(later, [s], model=late) == later == checked(later, [s], model=registered(late, **formal))


def test_rows_must_follow_the_output_the_model_declares():
    """产物按 no、yes 输出，行却按 yes、no 贴标签；版本、名单、截止、快照、请求与方向都合法。"""
    samples, splits, base = oof()
    swapped = {k: replace(a, states=("no", "yes")) for k, a in base.artifacts.items()}
    given = [replace(r, model_version=swapped[r.fold].version) for r in base.rows]
    formal = dict(exploratory=False, basis="按发出的训练数据登记")
    for models in (swapped, {k: registered(a, **formal) for k, a in swapped.items()}):
        with pytest.raises(ValueError, match="状态"):
            stacked(samples, splits, replace(base, rows=given, artifacts=models))
        with pytest.raises(ValueError, match="状态"):
            checked(given[:2], samples[:2], model=models[0])
    for change, message in (({"output": "other"}, "预测目标"), ({"feature_version": "old"}, "特征版本")):
        models = {k: replace(a, **change, preps={"static": made_from(vars(a) | change)}) for k, a in base.artifacts.items()}
        given = [replace(r, model_version=models[r.fold].version) for r in base.rows]
        with pytest.raises(ValueError, match=message):
            stacked(samples, splits, replace(base, rows=given, artifacts=models))
        with pytest.raises(ValueError, match=message):
            checked(given[:2], samples[:2], model=models[0])


def test_numeric_rows_must_use_the_registered_unit():
    s, a = sample(0), artifact(output="daily_high", states=(), unit="degF")
    given = rows([s], a, None, [ask(s)], np.array([71.5]), now_ns=NOW)
    assert checked(given, [s], output="daily_high", outcomes=None, model=a) == given
    celsius = artifact(output="daily_high", states=(), unit="degC")
    wrong = [replace(given[0], model_version=celsius.version)]
    for model in (celsius, registered(celsius, exploratory=False, basis="按发出的训练数据登记")):
        with pytest.raises(ValueError, match="单位"):
            checked(wrong, [s], output="daily_high", outcomes=None, model=model)
    split = Split(Scope(0, T0, frozenset(["old"])), frozenset([s.sample.sample_id]), {s.sample.sample_id: s.group_id, "old": "g"})
    c = artifact(output="daily_high", states=(), unit="degC", scope_sha256=split.scope.digest())
    r = replace(given[0], model_version=c.version, mode="out_of_fold", fold=0)
    with pytest.raises(ValueError, match="单位"):
        stack([Base([r], [ask(s)], "daily_high", ("value",), None, {0: c}, unit="degF")], [s], universe=[listed(s)], features=TABLE, splits=[split])


def test_mixed_events_of_one_sample_are_named_as_such():
    samples, splits, base = oof()
    mixed = [base.rows[0], replace(base.rows[0], event_ticker="F0"), *base.rows[1:]]
    with pytest.raises(ValueError, match="按事件分次"):
        checked(mixed, samples)
    with pytest.raises(ValueError, match="按事件分次"):
        stacked(samples, splits, replace(base, rows=mixed))


def test_splits_keep_training_and_held_out_groups_apart():
    groups = {"a": "g1", "b": "g2", "c": "g1"}
    assert Split(Scope(0, T0, frozenset("a")), frozenset("b"), groups).held == {"b"}
    for train, held in (("a", "a"), ("a", "c"), ("a", "z")):
        with pytest.raises(ValueError):
            Split(Scope(0, T0, frozenset(train)), frozenset(held), groups)


# ---- 共用概率接口 ----


def test_prediction_is_bound_to_every_input_including_sequences():
    s = sample(3, steps=[step(T0 + 2 * H)])
    a = artifact(feature_version=BOTH.feature_version)
    q = ask(s, BOTH)
    (r,) = rows([s], a, outcomes, [q], np.array([[0.7, 0.3]]), now_ns=NOW)
    r.check(s, listed(s), q, BOTH)
    p = prediction(r, q, a.card())
    p.check(q)
    assert p.p_yes("M3") == 0.7 and p.interval_level is None and p.p_abnormal == 0
    for other in (sample(3, steps=[step(T0 + 2 * H, (7, 5, None, None, 101, 5, None, None))]), sample(3, gap=5, steps=[step(T0 + 2 * H)]), sample(3, venue="b", steps=[step(T0 + 2 * H)]), sample(3, steps=[])):
        assert ask(other, BOTH).digest() != q.digest()
        with pytest.raises(ValueError, match="请求"):
            prediction(r, ask(other, BOTH), a.card())


def test_request_keeps_reasons_categories_and_visibility():
    q = ask(sample(1, gap=None, venue="b"))
    assert q.feature("gap").reason == "not_yet_available" and q.feature("venue=b").value == 1.0 and q.feature("open").value == 1.0
    assert ask(sample(1, gap=250)).feature("gap").value == 2.5


def test_abstention_reaches_the_shared_interface():
    s = sample(0)
    q = ask(s)
    (r,) = rows([s], artifact(), outcomes, [q], np.array([[0.7, 0.3]]), now_ns=NOW)
    got = prediction(abstain(r, "timeout"), q, artifact().card())
    assert isinstance(got, Abstention) and got.reason == "timeout"
    with pytest.raises(ValueError, match="模型"):
        prediction(r, q, artifact(seed=9).card())


def test_value_rows_are_not_probabilities():
    s = sample(0)
    a = artifact(output="daily_high", states=(), unit="degF")
    (r,) = rows([s], a, None, [ask(s)], np.array([71.5]), now_ns=NOW)
    with pytest.raises(ValueError, match="概率"):
        prediction(r, ask(s), a.card())


# ---- 推理入口 ----


def predictor(model=None, run=lambda s: np.tile([0.7, 0.3], (len(s), 1)), **kw):
    from kqr.learn.predictions import Predictor

    return Predictor(model or artifact(), run, outcomes, ask, **kw)


def test_predictor_gives_record_and_shared_answer_for_one_or_many():
    samples = [sample(i) for i in range(3)]
    many = predictor(clock=lambda: NOW)(samples)
    assert [r.sample_id for r, _ in many] == list(ids(samples)) and many[1] == predictor(clock=lambda: NOW)(samples[1:2])[0]
    row, p = many[2]
    p.check(ask(samples[2]))
    assert p.p_yes("M2") == 0.7 and row.request_digest == ask(samples[2]).digest() and row.generated_at_ns == NOW
    assert predictor()([]) == []


def test_predictor_reads_the_clock_after_the_model_ran():
    now = [T0]

    def slow(s):
        now[0] += 12 * S
        return np.array([[0.5, 0.5]])

    ((row, _),) = predictor(run=slow, clock=lambda: now[0])([sample(0)], mode="forward")
    assert row.available_at_ns == T0 + 12 * S and not row.usable_at(T0 + 10 * S)
