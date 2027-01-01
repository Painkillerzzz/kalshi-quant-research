"""共享数据入口的契约：样本键、时点、缺失、序列、预测与标签隔离。只用合成数据。"""

import ast
from dataclasses import replace
from pathlib import Path

import pytest

from kqr.data.hindsight import AuditRow, LabelRow
from kqr.data.manifest import Coverage, License, Manifest, Source
from kqr.data.types import Axis, FeatureSet, FeatureSpec, PredictionRow, Sample, Sequence, SequenceSpec, Slice, Stamp, Step, UniverseRow, Value
from kqr.models.interface import MarketTerms, State

T = 1_800_000_000 * 10**9
S = 10**9
SAMPLE = Sample("synthetic", "btc15m", ("event", "E1"), T, "btc15m-7/1")
BID = FeatureSpec("yes_bid_e4", "fixed", "USD", "最优买价", ("book",), places=4, max_age_ns=5 * S)
REGIME = FeatureSpec("vol_bucket", "category", "", "波动档位", ("index",), categories=("low", "high"))
BOOK = SequenceSpec("book", "grid", 60 * S, 4, (FeatureSpec("price", "fixed", "USD", "价", ("book",), places=4), FeatureSpec("size", "fixed", "contract", "量", ("book",), places=2)),
                    step_ns=S, axes=(Axis("side", ("bid", "ask")), Axis("level", ("0", "1"))))  # fmt: skip
SET = FeatureSet("btc15m-base", "1", (BID, REGIME), (BOOK,))


def stamp(at=T - S, **kw):
    return Stamp(("raw:1",), "V1", at, received_at_ns=at, **kw)


def step(at, n=8, **kw):
    return Step(at, tuple(range(n)), (None,) * n, stamp(at), **kw)


def piece(**kw):
    row = dict(
        sample=SAMPLE, snapshot_id="snap", feature_version=SET.feature_version, group_id="E1", terms=(),
        values=(Value("yes_bid_e4", 4200, stamp=stamp()), Value("vol_bucket", "low", stamp=stamp())),
        sequences=(Sequence("book", (step(T - 2 * S), step(T - S))),),
    )  # fmt: skip
    return Slice(**(row | kw))


# ---- 样本键 ----


def test_sample_id_is_pinned():
    """键一旦发布就不能变，改动规范化方式会在这里失败。"""
    assert SAMPLE.sample_id == "87704a3da82d59a2669a110cb30c9c3e0817c15cb52e0862cd1c62d730eb67fe"


@pytest.mark.parametrize("change", [{"environment": "demo"}, {"task": "x"}, {"entity": ("event", "E2")}, {"decision_time_ns": T + 1}, {"definition": "btc15m-7/2"}])
def test_every_key_part_changes_the_sample_id(change):
    assert replace(SAMPLE, **change).sample_id != SAMPLE.sample_id


def test_entity_parts_cannot_be_joined_into_another_entity():
    assert replace(SAMPLE, entity=("a", "b,c")).sample_id != replace(SAMPLE, entity=("a,b", "c")).sample_id


@pytest.mark.parametrize("bad", [{"environment": "live"}, {"entity": ()}, {"entity": ("event", "")}, {"decision_time_ns": True}, {"task": ""}])
def test_bad_sample_keys_are_rejected(bad):
    with pytest.raises(ValueError):
        replace(SAMPLE, **bad)


# ---- 样本全集 ----


def universe(**kw):
    return UniverseRow(**(dict(sample=SAMPLE, series_ticker="S", event_tickers=("E1",), tickers=("M1",), group_id="E1", expected_sources=("book",)) | kw))


def test_excluded_rows_keep_a_reason_known_by_the_decision():
    assert universe(excluded="definition_not_visible", excluded_known_at_ns=T).selected is False
    with pytest.raises(ValueError, match="事后"):
        universe(excluded="book_gap", excluded_known_at_ns=T + 1)
    with pytest.raises(ValueError):
        universe(excluded="book_gap")


def test_only_an_excluded_row_may_lack_an_event_or_market():
    for bad in (dict(tickers=()), dict(event_tickers=())):
        with pytest.raises(ValueError):
            universe(**bad)
    assert not universe(event_tickers=(), tickers=(), excluded="not_listed", excluded_known_at_ns=T).selected


# ---- 时点 ----


def test_v1_cannot_be_available_before_it_was_received_or_complete():
    with pytest.raises(ValueError):
        Stamp(("r",), "V1", T, received_at_ns=T + 1)
    with pytest.raises(ValueError):
        Stamp(("r",), "V1", T, received_at_ns=T, complete_at_ns=T + 1)
    with pytest.raises(ValueError, match="回补"):
        Stamp(("r",), "V2", T, received_at_ns=T)


def test_v3_has_only_an_assumed_time():
    assert Stamp(("r",), "V3", None, assumed_at_ns=T).visible_at_ns == T
    with pytest.raises(ValueError):
        Stamp(("r",), "V3", T)
    with pytest.raises(ValueError):
        Stamp(("r",), "V1", T, assumed_at_ns=T, received_at_ns=T)


def test_the_decision_instant_is_visible_and_the_next_nanosecond_is_not():
    values = lambda at: (Value("yes_bid_e4", 1, stamp=stamp(at)), Value("vol_bucket", "low", stamp=stamp()))  # noqa: E731
    piece(values=values(T))
    with pytest.raises(ValueError, match="决策之后"):
        piece(values=values(T + 1))


def test_future_steps_and_future_missing_evidence_are_rejected():
    with pytest.raises(ValueError, match="决策之后"):
        piece(sequences=(Sequence("book", (step(T + 1),)),))
    with pytest.raises(ValueError, match="决策之后"):
        piece(values=(Value("yes_bid_e4", None, "conflict", stamp(T + 1)),))


def test_a_published_future_event_is_allowed():
    """已发布的赛程：步的时刻在未来，可见时刻在过去。"""
    piece(sequences=(Sequence("book", (Step(T + 3600 * S, (1,) * 8, (None,) * 8, stamp()),)),))


def test_unproven_evidence_needs_an_exploratory_slice():
    v3 = (Value("yes_bid_e4", 1, stamp=Stamp(("r",), "V3", None, assumed_at_ns=T)),)
    with pytest.raises(ValueError, match="探索"):
        piece(values=v3)
    assert piece(values=v3, exploratory=True)


def test_future_contract_terms_are_rejected():
    terms = MarketTerms("M1", "d", "greater_or_equal", "1", None, "USD", T + S, "raw:2", "V1", T + 1)
    with pytest.raises(ValueError, match="决策之后"):
        piece(terms=(terms,))


def test_expired_values_must_be_given_as_stale():
    with pytest.raises(ValueError, match="有效期"):
        piece(values=(Value("yes_bid_e4", 1, stamp=stamp(), valid_until_ns=T),))
    piece(values=(Value("yes_bid_e4", None, "stale", stamp(), valid_until_ns=T),))


# ---- 缺失 ----


def test_zero_is_a_value_and_missing_needs_a_reason():
    assert Value("x", 0, stamp=stamp()).value == 0
    for bad in (dict(value=None), dict(value=1, reason="stale", stamp=stamp()), dict(value=1), dict(value=None, reason="conflict"), dict(value=None, reason="whatever")):
        with pytest.raises(ValueError):
            Value("x", **bad)


def test_cells_carry_their_own_reason():
    Step(T, (1, None), (None, "no_level"), stamp(T))
    for values, reasons in (((1, None), (None, None)), ((1, 2), (None, "no_level")), ((1,), (None, None))):
        with pytest.raises(ValueError):
            Step(T, values, reasons, stamp(T))
    Step(T, (None,), ("not_yet_available",), None)
    with pytest.raises(ValueError):
        Step(T, (None,), ("conflict",), None)


def test_an_empty_sequence_needs_a_reason():
    Sequence("book", (), "not_yet_available")
    with pytest.raises(ValueError):
        Sequence("book", ())


def test_steps_are_ordered_by_time_then_sequence_number():
    a, b = step(T - S), Step(T - S, (1,) * 8, (None,) * 8, stamp(T - S, seq=1))
    Sequence("book", (a, b))
    for bad in ((b, a), (a, a)):
        with pytest.raises(ValueError, match="顺序"):
            Sequence("book", bad)


# ---- 特征清单 ----


def test_feature_version_follows_every_registered_field():
    others = [replace(BID, max_age_ns=6 * S), replace(BID, places=3), replace(BID, unit="c"), replace(BID, source=("x",)), replace(BID, min_tier="V1")]
    assert len({replace(SET, features=(x, REGIME)).feature_version for x in (BID, *others)}) == len(others) + 1


@pytest.mark.parametrize("name", ["result", "settlement_value", "m.expiration_value"])
def test_label_fields_cannot_be_registered_as_features(name):
    with pytest.raises(ValueError, match="标签"):
        replace(BID, name=name)


def test_slice_must_match_the_registered_set():
    SET.check(piece())
    bad = [
        piece(feature_version="other"),
        piece(values=(Value("yes_bid_e4", 1, stamp=stamp()),)),  # 漏一项
        piece(values=(Value("vol_bucket", "low", stamp=stamp()), Value("yes_bid_e4", 1, stamp=stamp()))),  # 次序
        piece(values=(Value("yes_bid_e4", 0.42, stamp=stamp()), Value("vol_bucket", "low", stamp=stamp()))),  # 定点列给了浮点
        piece(sequences=(Sequence("book", (step(T - S, 7),)),)),  # 宽度
        piece(sequences=(Sequence("book", tuple(step(T - i * S) for i in range(5, 0, -1))),)),  # 步数
        piece(sequences=(Sequence("book", (step(T - 61 * S),)),)),  # 超出回看
    ]
    for s in bad:
        with pytest.raises(ValueError):
            SET.check(s)


def test_a_category_outside_the_vocabulary_is_kept_as_is():
    """未知类别由训练侧走未知值路径，数据层不改写也不丢弃。"""
    SET.check(piece(values=(Value("yes_bid_e4", 1, stamp=stamp()), Value("vol_bucket", "extreme", stamp=stamp()))))


def test_evidence_below_the_registered_tier_is_rejected():
    strict = replace(SET, features=(replace(BID, min_tier="V1"), REGIME))
    v2 = Value("yes_bid_e4", 1, stamp=Stamp(("r",), "V2", T - S))
    with pytest.raises(ValueError, match="档位"):
        strict.check(piece(feature_version=strict.feature_version, values=(v2, Value("vol_bucket", "low", stamp=stamp()))))


# ---- 内容摘要 ----


def test_content_digest_ignores_where_the_evidence_is_stored():
    moved = replace(stamp(), evidence_ids=("other-segment:9",))
    a, b = piece(), piece(snapshot_id="later", values=(Value("yes_bid_e4", 4200, stamp=moved), Value("vol_bucket", "low", stamp=stamp())))
    assert a.content_sha256() == b.content_sha256()


@pytest.mark.parametrize("value", [Value("yes_bid_e4", 4201, stamp=stamp()), Value("yes_bid_e4", 4200, stamp=stamp(T - 2 * S)), Value("yes_bid_e4", None, "stale", stamp())])
def test_content_digest_follows_value_time_and_reason(value):
    assert piece(values=(value, piece().values[1])).content_sha256() != piece().content_sha256()


# ---- 接到既有概率模型接口 ----


TERMS = MarketTerms("M1", "d", "greater_or_equal", "1", None, "USD", T + S, "raw:2", "V1", T - S)


def test_slice_becomes_a_prediction_request_for_statistical_models():
    r = piece(terms=(TERMS,)).request("S", "E1", SET, names=("yes_bid_e4",))
    assert (r.feature("yes_bid_e4").value, r.decision_time_ns, r.feature_version) == (0.42, T, SET.feature_version)
    with pytest.raises(ValueError, match="清单之外"):
        piece(terms=(TERMS,)).request("S", "E1", SET, names=("nope",))


def test_the_request_digest_covers_categories_and_sequences():
    ask = lambda **kw: piece(terms=(TERMS,), **kw).request("S", "E1", SET)  # noqa: E731
    r = ask()
    assert r.feature("vol_bucket=low").value == 1 and r.feature("book").value == 2
    bid, bucket = piece().values
    changed = [ask(values=(bid, replace(bucket, value="high"))), ask(sequences=(Sequence("book", (step(T - 2 * S), step(T))),)), ask(sequences=(Sequence("book", (), "not_yet_available"),))]
    assert len({x.digest() for x in (r, *changed)}) == 4
    assert changed[1].feature("book").available_at_ns == T


def test_sequence_digest_ignores_where_the_evidence_is_stored():
    a = Sequence("book", (step(T),))
    b = Sequence("book", (replace(step(T), stamp=replace(stamp(T), evidence_ids=("elsewhere",))),))
    assert a.content_sha256() == b.content_sha256() != Sequence("book", (step(T - S),)).content_sha256()


# ---- 预测 ----


def prediction(**kw):
    row = dict(
        sample_id=SAMPLE.sample_id, snapshot_id="snap", feature_version=SET.feature_version, group_id="E1", decision_time_ns=T, output="settlement",
        model_id="m", model_version="1", request_digest="r", mode="forward", generated_at_ns=T + S, available_at_ns=T + S, train_cutoff_ns=T - 2 * S, model_ready_at_ns=T - S,
        states=(State("up", 0.6, ("M1",)), State("down", 0.4), State("abnormal", 0.0, abnormal=True)),
    )  # fmt: skip
    return PredictionRow(**(row | kw))


def test_offline_predictions_cannot_claim_to_have_been_available():
    assert prediction(mode="offline", available_at_ns=None).usable_at(T + 10 * S) is False
    with pytest.raises(ValueError, match="前向"):
        prediction(mode="offline")
    with pytest.raises(ValueError, match="前向"):
        prediction(available_at_ns=None)


def test_a_forward_prediction_is_usable_only_after_it_finished():
    p = prediction()
    assert (p.usable_at(T), p.usable_at(T + S)) == (False, True)
    with pytest.raises(ValueError):
        prediction(available_at_ns=T)
    with pytest.raises(ValueError):
        prediction(generated_at_ns=T - 1, available_at_ns=T)


def test_training_cutoff_must_not_pass_the_decision():
    with pytest.raises(ValueError, match="训练"):
        prediction(train_cutoff_ns=T + 1)


def test_a_model_finished_after_the_decision_cannot_be_forward():
    for bad in (T + 1, None, T - 3 * S):  # 决策后才就绪；没有写；早于训练截止
        with pytest.raises(ValueError, match="就绪"):
            prediction(model_ready_at_ns=bad)
    assert prediction(mode="offline", available_at_ns=None, model_ready_at_ns=T + S)


def test_out_of_fold_predictions_name_their_fold():
    assert prediction(mode="out_of_fold", fold=0, available_at_ns=None)
    with pytest.raises(ValueError):
        prediction(mode="out_of_fold", available_at_ns=None)


def test_abstention_is_not_a_probability():
    assert prediction(states=(), abstained="timeout")
    for bad in (dict(states=()), dict(abstained="timeout"), dict(states=(State("up", 0.5), State("down", 0.4)))):
        with pytest.raises(ValueError):
            prediction(**bad)


def test_blank_reasons_and_identifiers_do_not_count_as_given():
    label = dict(environment="synthetic", event_ticker="E1", ticker="M1", revision=0, regime="r", result=None, yes_value_e4=None, final_value_raw=None, settled_at_ns=T, tier="V1", available_at_ns=T)
    audit = dict(sample_id="s", snapshot_id="p", source="book", state="gap", cause="late", method="m")
    assert LabelRow(**label, evidence_ids=("e",), reason="withdrawn") and AuditRow(**audit)
    for blank in ("", " ", "\t"):
        for make in (
            lambda b: prediction(states=(), abstained=b),
            lambda b: universe(excluded=b, excluded_known_at_ns=T),
            lambda b: universe(tickers=("M1", b)),
            lambda b: LabelRow(**label, evidence_ids=("e",), reason=b),
            lambda b: LabelRow(**label, evidence_ids=("e", b), reason="withdrawn"),
            lambda b: AuditRow(**(audit | {"cause": b})),
            lambda b: AuditRow(**(audit | {"method": b})),
        ):
            with pytest.raises(ValueError):
                make(blank)


def test_a_restored_prediction_is_checked_against_its_slice_and_request():
    """各字段单独合法也不够：换成别的样本、时刻、快照、特征、分组或请求都要拒绝。"""
    terms = (MarketTerms("M1", "d", "greater", "1", None, "USD", T + 60 * S, "c:1", "V1", T - S),)
    source = piece(terms=terms)
    request = source.request("S", "E1", SET)
    good = prediction(request_digest=request.digest())
    good.check(source, request, SET)
    for bad in (dict(sample_id="other"), dict(decision_time_ns=T - S, model_ready_at_ns=T - 2 * S), dict(snapshot_id="other"), dict(feature_version="other"), dict(group_id="other"), dict(request_digest="other"), dict(exploratory=True)):
        with pytest.raises(ValueError, match="不是"):
            replace(good, **bad).check(source, request, SET)
    others = piece(terms=terms, sample=replace(SAMPLE, decision_time_ns=T + S)), piece(terms=terms, values=(Value("yes_bid_e4", 4300, stamp=stamp()), source.values[1])), piece(terms=(replace(terms[0], evidence_id="c:2"),))
    for other in others:  # 摘要与请求自洽，但请求来自另一份切片
        foreign = other.request("S", "E1", SET)
        with pytest.raises(ValueError, match="请求"):
            replace(good, request_digest=foreign.digest()).check(source, foreign, SET)
    part = source.request("S", "E1", SET, ["yes_bid_e4"])
    replace(good, request_digest=part.digest()).check(source, part, SET)  # 只用其中一部分特征的模型


def test_a_fold_number_is_not_negative():
    with pytest.raises(ValueError):
        prediction(mode="out_of_fold", fold=-1, available_at_ns=None)


def test_numeric_and_quantile_outputs():
    assert prediction(states=(), value=71.5, unit="degF", quantiles=(("0.1", 68.0), ("0.9", 75.0)))
    for bad in (dict(quantiles=(("0.9", 75.0), ("0.1", 68.0))), dict(quantiles=(("0.1", 75.0), ("0.9", 68.0))), dict(value=1.0, unit="")):
        with pytest.raises(ValueError):
            prediction(**(dict(states=(), unit="degF") | bad))


# ---- 标签隔离 ----


def test_labels_know_when_they_became_known():
    row = dict(environment="synthetic", event_ticker="E1", ticker="M1", revision=0, regime="r", result="yes", yes_value_e4=10_000, final_value_raw="1", settled_at_ns=T, evidence_ids=("e",))
    assert LabelRow(**row, tier="V1", available_at_ns=T).known_at_ns() == T
    v3 = LabelRow(**row, tier="V3", available_at_ns=None, assumed_at_ns=T)
    assert (v3.known_at_ns(), v3.known_at_ns(exploratory=True)) == (None, T)
    with pytest.raises(ValueError):
        LabelRow(**(row | {"yes_value_e4": 0}), tier="V1", available_at_ns=T)
    with pytest.raises(ValueError):
        LabelRow(**(row | {"result": None, "yes_value_e4": None}), tier="V1", available_at_ns=T)


def test_prediction_inputs_cannot_reach_labels_or_model_frameworks():
    allowed = {"types.py": {"kqr.core", "kqr.models.interface"}, "manifest.py": {"kqr.core"}}
    for name, ok in allowed.items():
        tree = ast.parse((Path("src/kqr/data") / name).read_text(encoding="utf-8"))
        found = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert all(any(m == p or m.startswith(p + ".") for p in ok) for m in found if m.startswith("kqr"))
        assert not {m.split(".")[0] for m in found} & {"numpy", "pandas", "torch", "sklearn", "pyarrow", "anthropic", "openai"}


# ---- 清单 ----


def source(**kw):
    return Source(**(dict(name="brti", license=License(local_use="allowed", basis="用户确认"), coverage=Coverage()) | kw))


def test_unknown_permission_counts_as_denied():
    s = source()
    assert s.license.allows("local_use") and not s.license.allows("external_transfer") and not s.license.allows("training")
    with pytest.raises(ValueError):
        s.license.allows("anything")
    with pytest.raises(ValueError, match="依据"):
        License(training="allowed")


def test_unreported_coverage_stays_unknown():
    c = Coverage()
    assert (c.records, c.expected, c.missing) == (None, None, None)
    assert Coverage(expected=10, records=7).missing == 3


def test_snapshot_id_follows_inputs_and_not_their_order():
    m = Manifest("synthetic", "0" * 40, T, T + S, (source(), source(name="book")), (("a", "1" * 64), ("b", "2" * 64)), T, {"rules": "1"}, SET.feature_version, 7)
    assert replace(m, inputs=m.inputs[::-1], sources=m.sources[::-1]).snapshot_id == m.snapshot_id
    assert replace(m, inputs=m.inputs[:1]).snapshot_id != m.snapshot_id
    assert replace(m, commit="1" * 40).snapshot_id != m.snapshot_id
