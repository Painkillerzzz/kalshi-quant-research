from dataclasses import replace

import pytest
from learn_samples import BOTH, H, HAVE, S, T0, TABLE, ids, needs, piece, step

from kqr.data.types import UniverseRow
from kqr.models.interface import Abstention, MarketTerms

pytestmark = needs("numpy")
if HAVE["numpy"]:
    import numpy as np

    from kqr.learn.artifact import Artifact
    from kqr.learn.predictions import abstain, check, prediction, rows, stack
    from kqr.learn.training import Scope

NOW = T0 + 99 * H


def artifact(**kw):
    base = dict(
        model_id="unit-linear", output="settlement", states=("yes", "no"), unit="", feature_version=TABLE.feature_version, fold=0, cutoff_ns=T0, scope_sha256="f" * 64, training_digest="t" * 64,
        training_samples=3, snapshot_id="snap", seed=7, config={"l2": 0.001}, preps={"static": {"style": "linear"}}, arrays={"w": np.arange(4.0).reshape(2, 2)}, code="abc", environment={"numpy": "x"},
        ready_at_ns=T0, exploratory=False,
    )  # fmt: skip
    return Artifact(**base | kw)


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


def checked(given, samples, **kw):
    base = dict(output="settlement", outcomes=outcomes, now_ns=NOW, universe=[listed(s) for s in samples], requests=[ask(s) for s in samples], features=TABLE)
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
    with pytest.raises(ValueError, match="事件"):
        stack([got["E0"], got["F0"]], [s])


def test_exploratory_models_only_serve_exploratory_samples():
    model = artifact(exploratory=True)
    with pytest.raises(ValueError, match="探索"):
        made(model=model)
    samples = [sample(0, exploratory=True)]
    (r,) = rows(samples, model, outcomes, [ask(samples[0])], np.array([[0.7, 0.3]]), now_ns=NOW)
    r.check(samples[0], listed(samples[0]), ask(samples[0]), TABLE)


# ---- 二级模型 ----


def test_stacking_takes_only_out_of_fold_rows():
    samples, given = made(mode="out_of_fold")
    assert stack([given, given], samples).shape == (2, 4) and stack([given], samples)[0].tolist() == [0.7, pytest.approx(0.3)]
    with pytest.raises(ValueError, match="折外"):
        stack([made()[1]], samples)
    with pytest.raises(ValueError, match="样本键"):
        stack([given[:1]], samples)
    assert np.isnan(stack([[abstain(given[0], "late"), given[1]]], samples)[0]).all()


def test_out_of_fold_rows_must_not_come_from_that_folds_training_set():
    samples, given = made(mode="out_of_fold")
    scopes = {0: Scope(0, T0, frozenset([samples[1].sample.sample_id]))}
    with pytest.raises(ValueError, match="折外"):
        stack([given], samples, scopes=scopes)
    assert len(stack([given], samples, scopes={0: Scope(0, T0, frozenset())})) == 2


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
