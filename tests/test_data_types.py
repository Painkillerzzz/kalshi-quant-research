"""共享数据入口的契约：样本键、时点、缺失、序列、预测与标签隔离。只用合成数据。"""

import ast
from dataclasses import replace
from pathlib import Path

import pytest

from kqr.data.hindsight import AuditRow, LabelRow, TargetRow, history, known_by
from kqr.data.manifest import Coverage, License, Manifest, Source
from kqr.data.types import MISSING, UNOBSERVED, Axis, FeatureSet, FeatureSpec, PredictionRow, Sample, Sequence, SequenceSpec, Slice, Stamp, Step, UniverseRow, Value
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
    return Stamp(**(dict(evidence_ids=("raw:1",), tier="V1", available_at_ns=at, received_at_ns=at, age_from_ns=at) | kw))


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


def test_v1_needs_a_receipt_and_v2_a_positive_delay():
    with pytest.raises(ValueError, match="收到"):
        Stamp(("r",), "V1", T)
    with pytest.raises(ValueError, match="齐套"):
        Stamp(("r",), "V2", T)
    for basis in ("record", "query", "derived"):
        for late in (T, T + 1):
            with pytest.raises(ValueError):
                Stamp(("r",), "V2", T, complete_at_ns=late, basis=basis)
        assert Stamp(("r",), "V2", T, complete_at_ns=T - 1, basis=basis)
    assert Stamp(("r",), "V1", T, basis="query") and Stamp(("r",), "V2", T, basis="derived")
    with pytest.raises(ValueError):
        Stamp(("r",), "V1", T, received_at_ns=T, basis="guess")


def aged(age_from, at=T, **kw):
    """限龄 5 秒的买价。收到时刻另给，与龄期起点无关。"""
    return piece(values=(Value("yes_bid_e4", 1, stamp=stamp(at, age_from_ns=age_from), **kw), Value("vol_bucket", "low", stamp=stamp())))


def test_the_registered_age_limit_is_enforced():
    SET.check(aged(T - 5 * S))  # 恰好 5 秒仍可用
    for old in (aged(T - 5 * S - 1), aged(T - 6 * S, at=T - 6 * S), aged(T - 3600 * S)):  # 超出 1 纳秒；无有效期的旧报价；旧内容刚刚收到
        with pytest.raises(ValueError, match="龄期上限"):
            SET.check(old)
    for unknown in (aged(None), aged(T + 1)):  # 没有写起点；起点在将来
        with pytest.raises(ValueError, match="龄期起点"):
            SET.check(unknown)
    SET.check(piece(values=(Value("yes_bid_e4", None, "stale", stamp(T - 6 * S)), Value("vol_bucket", "low", stamp=stamp(age_from_ns=None)))))  # 已写作缺失；不限龄的不必写


def test_each_step_has_its_own_moment_of_ageing():
    """等距网格以该步时刻计龄，其余以决策时刻计龄；已发布的未来预报照常可用。"""
    channel = replace(BID, name="c")
    grid = SequenceSpec("s", "grid", 60 * S, 9, (channel,), step_ns=S)
    row = lambda at, age: Sequence("s", (Step(at, (1,), (None,), stamp(age)),))  # noqa: E731
    grid.check(row(T - 20 * S, T - 25 * S), T)
    with pytest.raises(ValueError, match="龄期上限"):
        grid.check(row(T - 20 * S, T - 25 * S - 1), T)
    source = replace(grid, time_axis="source", step_ns=None)
    source.check(row(T + 3600 * S, T - 5 * S), T)
    for at in (T - 20 * S, T + 3600 * S):
        with pytest.raises(ValueError, match="龄期上限"):
            source.check(row(at, T - 6 * S), T)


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


@pytest.mark.parametrize("reason", sorted(set(MISSING) - set(UNOBSERVED)))
def test_a_missing_reason_that_states_a_fact_needs_visible_evidence(reason):
    """停牌、收盘、未开赛等是对外界的判断，事后才确认的不能成为决策信号。值、单元与空序列同样对待。"""
    makers = (
        lambda e: dict(values=(Value("yes_bid_e4", None, reason, e),)),
        lambda e: dict(sequences=(Sequence("book", (Step(T, (None,), (reason,), e),)),)),
        lambda e: dict(sequences=(Sequence("book", (), reason, stamp=e),)),
    )
    for make in makers:
        with pytest.raises(ValueError, match="证据"):
            make(None)
        with pytest.raises(ValueError, match="决策之后"):
            piece(**make(stamp(T + 1)))
        with pytest.raises(ValueError, match="探索"):
            piece(**make(Stamp(("r",), "V3", None, assumed_at_ns=T)))
        piece(**make(stamp(T)))


@pytest.mark.parametrize("reason", UNOBSERVED)
def test_having_observed_nothing_needs_no_evidence(reason):
    piece(values=(Value("yes_bid_e4", None, reason),), sequences=(Sequence("book", (), reason),))


def test_sequence_level_evidence_belongs_to_an_empty_sequence():
    with pytest.raises(ValueError):
        Sequence("book", (step(T),), stamp=stamp())
    strict = replace(SET, sequences=(replace(BOOK, channels=tuple(replace(c, min_tier="V1") for c in BOOK.channels)),))
    v2 = Stamp(("r",), "V2", T, complete_at_ns=T - S)
    with pytest.raises(ValueError, match="档位"):
        strict.check(piece(feature_version=strict.feature_version, sequences=(Sequence("book", (), "halted", stamp=v2),)))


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
    v2 = Value("yes_bid_e4", 1, stamp=Stamp(("r",), "V2", T - S, complete_at_ns=T - 2 * S, age_from_ns=T - 2 * S))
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
    r = piece(terms=(TERMS,)).request(universe(), SET, names=("yes_bid_e4",))
    assert (r.feature("yes_bid_e4").value, r.decision_time_ns, r.feature_version) == (0.42, T, SET.feature_version)
    with pytest.raises(ValueError, match="清单之外"):
        piece(terms=(TERMS,)).request(universe(), SET, names=("nope",))


def test_the_request_digest_covers_categories_and_sequences():
    ask = lambda **kw: piece(terms=(TERMS,), **kw).request(universe(), SET)  # noqa: E731
    r = ask()
    assert r.feature("vol_bucket=low").value == 1 and r.feature("book").value == 2
    bid, bucket = piece().values
    changed = [ask(values=(bid, replace(bucket, value="high"))), ask(sequences=(Sequence("book", (step(T - 2 * S), step(T))),)), ask(sequences=(Sequence("book", (), "not_yet_available"),))]
    assert len({x.digest() for x in (r, *changed)}) == 4
    assert changed[1].feature("book").available_at_ns == T


def test_a_wholly_missing_sequence_is_still_bound_by_the_request():
    """没有任何证据时不能带证据标识，步数、位置、单元原因与截断标志仍须分得开。"""
    gap = lambda at, *reasons: Step(at, (None,) * 8, reasons * 4, None)  # noqa: E731
    a, b = "not_yet_available", "not_collected"
    shapes = [(gap(T, a, a),), (gap(T - S, a, a), gap(T, a, a)), (gap(T - S, a, a),), (gap(T, a, b),), (gap(T, b, a),)]
    options = [Sequence("book", x) for x in shapes] + [Sequence("book", shapes[0], truncated=True), Sequence("book", (), a)]
    asked = [piece(terms=(TERMS,), sequences=(q,)).request(universe(), SET) for q in options]
    assert len({r.digest() for r in asked}) == len(options)
    assert all(r.feature("book").value is None and not r.feature("book").evidence_ids for r in asked)
    closed = [piece(terms=(TERMS,), sequences=(Sequence("book", (), "closed", stamp=stamp(evidence_ids=(e,))),)).request(universe(), SET) for e in ("x", "y")]
    assert closed[0].digest() == closed[1].digest() and closed[0].feature("book").available_at_ns == T - S


def two_events(**kw):
    return universe(**(dict(event_tickers=("E1", "E2"), tickers=("M1", "M2", "M3"), ticker_events=("E1", "E2", "E2")) | kw))


def test_markets_are_listed_per_event():
    assert (two_events().markets("E1"), two_events().markets("E2"), universe().markets("E1")) == (("M1",), ("M2", "M3"), ("M1",))
    for bad in (dict(ticker_events=()), dict(ticker_events=("E1", "E2")), dict(ticker_events=("E1",) * 3), dict(ticker_events=("E1", "E2", "E3"))):
        with pytest.raises(ValueError, match="事件"):
            two_events(**bad)
    with pytest.raises(ValueError, match="不含"):
        universe().markets("E2")


def test_a_request_takes_its_event_and_markets_from_the_universe():
    terms = tuple(replace(TERMS, ticker=m) for m in ("M1", "M2", "M3"))
    both = piece(terms=terms)
    assert [m.ticker for m in both.request(two_events(), SET, event_ticker="E2").markets] == ["M2", "M3"]
    for source, row, event in (
        (both, two_events(), None),  # 没有点名
        (both, two_events(), ""),
        (both, two_events(), " "),
        (both, two_events(), "E3"),
        (piece(terms=(TERMS,)), universe(), ""),  # 只有一个事件时，显式给出的也须对得上
        (piece(terms=terms[:2]), two_events(), "E2"),  # 漏了一个分桶
        (both, universe(), "E1"),  # 条款含名单之外的市场
        (piece(terms=(TERMS,)), universe(sample=replace(SAMPLE, decision_time_ns=T + S)), None),
        (piece(terms=(TERMS,)), universe(group_id="other"), None),
    ):
        with pytest.raises(ValueError):
            source.request(row, SET, event_ticker=event)


def test_a_request_is_made_only_from_data_that_fits_the_registered_set():
    """直接调用 request 也要核对：错的输入一旦交给模型，写入预测时再查已经晚了。"""
    ask = lambda s, f=SET, names=None: replace(s, terms=(TERMS,)).request(universe(), f, names)  # noqa: E731
    assert ask(aged(T - 5 * S)).feature("yes_bid_e4").value == 0.0001
    with pytest.raises(ValueError, match="龄期上限"):
        ask(aged(T - 5 * S - 1))
    with pytest.raises(ValueError, match="版本"):
        ask(piece(), replace(SET, features=(replace(BID, places=2), REGIME)))
    bid, bucket = piece().values
    strict = replace(SET, features=(replace(BID, min_tier="V1"), REGIME))
    for bad in (
        piece(sequences=(Sequence("book", (step(T, 7),)),)),  # 宽度
        piece(sequences=(Sequence("book", tuple(step(T - i * S) for i in range(5, 0, -1))),)),  # 步数
        piece(values=(replace(bid, value=0.42), bucket)),  # 类型
        piece(values=(bucket, bid)),  # 次序
        piece(values=(bid, bid)),
        piece(values=(bid, bucket, replace(bid, name="extra"))),
    ):
        with pytest.raises(ValueError):
            ask(bad)
    v2 = replace(bid, stamp=Stamp(("r",), "V2", T, complete_at_ns=T - S, age_from_ns=T - S))
    with pytest.raises(ValueError, match="档位"):
        ask(piece(feature_version=strict.feature_version, values=(v2, bucket)), strict)
    assert [f.name for f in ask(piece(), names=["vol_bucket"]).features] == ["vol_bucket=low"]  # 只用一部分
    assert [f.name for f in ask(piece(values=(bucket,), sequences=())).features] == ["vol_bucket=low"]  # 只读了一部分列


def test_sequence_digest_ignores_where_the_evidence_is_stored():
    a = Sequence("book", (step(T),))
    b = Sequence("book", (replace(step(T), stamp=replace(stamp(T), evidence_ids=("elsewhere",))),))
    assert a.content_sha256() == b.content_sha256() != Sequence("book", (step(T - S),)).content_sha256()


# ---- 预测 ----


def prediction(**kw):
    row = dict(
        sample_id=SAMPLE.sample_id, snapshot_id="snap", feature_version=SET.feature_version, group_id="E1", decision_time_ns=T, event_ticker="E1", output="settlement",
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
    request = source.request(universe(), SET)
    good = prediction(request_digest=request.digest())
    good.check(source, universe(), request, SET)
    for bad in (dict(sample_id="other"), dict(decision_time_ns=T - S, model_ready_at_ns=T - 2 * S), dict(snapshot_id="other"), dict(feature_version="other"), dict(group_id="other"), dict(request_digest="other"), dict(exploratory=True)):
        with pytest.raises(ValueError, match="不是"):
            replace(good, **bad).check(source, universe(), request, SET)
    others = piece(terms=terms, sample=replace(SAMPLE, decision_time_ns=T + S)), piece(terms=terms, values=(Value("yes_bid_e4", 4300, stamp=stamp()), source.values[1])), piece(terms=(replace(terms[0], evidence_id="c:2"),))
    for other in others:  # 摘要与请求自洽，但请求来自另一份切片
        foreign = other.request(universe(sample=other.sample), SET)
        with pytest.raises(ValueError, match="请求"):
            replace(good, request_digest=foreign.digest()).check(source, universe(), foreign, SET)
    part = source.request(universe(), SET, ["yes_bid_e4"])
    replace(good, request_digest=part.digest()).check(source, universe(), part, SET)  # 只用其中一部分特征的模型


def test_a_prediction_cannot_name_another_event_series_or_market():
    """请求与摘要自洽也不够：系列、事件、市场以样本全集为准。"""
    source = piece(terms=(TERMS,))
    request = source.request(universe(), SET)
    for bad in (dict(event_ticker="E2"), dict(series_ticker="S2"), dict(markets=(replace(TERMS, ticker="M2"),))):
        forged = replace(request, **bad)
        with pytest.raises(ValueError):
            prediction(request_digest=forged.digest()).check(source, universe(), forged, SET)
    other = (State("up", 0.6, ("M2",)), State("down", 0.4), State("abnormal", 0.0, abnormal=True))
    with pytest.raises(ValueError):
        prediction(request_digest=request.digest(), states=other).check(source, universe(), request, SET)
    prediction(request_digest=request.digest(), intervals=(("M1", 0.5, 0.7),), interval_level="0.9").check(source, universe(), request, SET)
    with pytest.raises(ValueError, match="全部市场"):
        prediction(request_digest=request.digest(), intervals=(("M1", 0.5, 0.7), ("M2", 0.0, 0.1))).check(source, universe(), request, SET)
    prediction(request_digest=request.digest(), output="daily_high", states=(), value=71.5, unit="degF").check(source, universe(), request, SET)


def test_predictions_for_two_events_of_one_sample_are_kept_apart():
    """两个事件各有一行，弃权与数值输出也分得开；归属以请求为准。"""
    source = piece(terms=tuple(replace(TERMS, ticker=m) for m in ("M1", "M2", "M3")))
    row, asked = two_events(), {}
    outputs = (dict(states=(State("no", 1.0), State("abnormal", 0.0, abnormal=True))), dict(states=(), abstained="timeout"), dict(states=(), value=1.0, unit="pt"))
    for out in outputs:
        made = []
        for event in ("E1", "E2"):
            asked[event] = source.request(row, SET, event_ticker=event)
            made.append(prediction(event_ticker=event, request_digest=asked[event].digest(), **out))
            made[-1].check(source, row, asked[event], SET)
        assert made[0].key != made[1].key
        assert replace(made[0], generated_at_ns=T).key == made[0].key == replace(made[0], request_digest="other").key  # 同一对象的重复与冲突仍落在同一主键
        with pytest.raises(ValueError, match="请求"):
            replace(made[0], event_ticker="E2").check(source, row, asked["E1"], SET)
    with pytest.raises(ValueError):
        prediction(event_ticker=" ")


def test_a_distribution_obeys_the_model_interface():
    up, down, odd = prediction().states
    for bad in (
        dict(states=(up, down)),  # 没有异常结算状态
        dict(states=(up, replace(down, probability=0.4), odd, replace(odd, name="odd2"))),
        dict(states=(up, replace(down, probability=0.4 + 1e-6), odd)),
        dict(intervals=(("M1", 0.1, 0.2),)),  # YES 概率 0.6 不在区间内
        dict(intervals=(("M1", 0.5, 0.7), ("M1", 0.4, 0.8))),
        dict(intervals=(("M2", 0.0, 0.1),)),  # 漏了 YES 市场
        dict(interval_level="0.9"),  # 没有区间却写覆盖率
        dict(states=(), value=1.0, unit="degF", intervals=(("M1", 0.5, 0.7),)),
    ):
        with pytest.raises(ValueError):
            prediction(**bad)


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


def result(observation=0, revision=0, at=T, **kw):
    row = dict(environment="synthetic", event_ticker="E1", ticker="M1", revision=revision, regime="r", result="yes", yes_value_e4=10_000, final_value_raw=None, settled_at_ns=None,
               evidence_ids=(f"e{revision}.{observation}",), tier="V1", available_at_ns=at, observation=observation)  # fmt: skip
    return LabelRow(**(row | kw))


def test_later_details_of_one_revision_neither_leak_nor_delay_the_result():
    """T1 得知结果，T2 同一修订补齐最终值，T3 撤回：三个截止点各自还原。"""
    first, filled = result(), result(1, at=T + S, final_value_raw="71", settled_at_ns=T)
    withdrawn = result(0, 1, T + 2 * S, result=None, yes_value_e4=None, reason="withdrawn")
    rows = [withdrawn, filled, first, filled]  # 乱序且重复导入
    assert history(rows) == (first, filled, withdrawn)
    assert [known_by(rows, t) for t in (T - 1, T, T + S - 1, T + S, T + 2 * S)] == [None, first, first, filled, withdrawn]
    same = result(1, at=T, final_value_raw="71")  # 同一时刻的两次观测以观测序号为先后
    assert known_by([same, first], T) == same
    with pytest.raises(ValueError, match="主键相同"):
        history([first, replace(first, final_value_raw="71")])
    with pytest.raises(ValueError, match="更早"):
        history([first, result(1, at=T - 1, final_value_raw="71")])
    with pytest.raises(ValueError, match="同一个市场"):
        history([first, replace(first, ticker="M2")])


def test_one_revision_cannot_rewrite_what_is_already_settled():
    """同一修订只补齐，改写、清空与撤回都须另立修订。"""
    first = result(final_value_raw="71", settled_at_ns=T)
    later = lambda **kw: replace(first, observation=1, available_at_ns=T + S, **kw)  # noqa: E731
    for bad in (
        dict(result="no", yes_value_e4=0),
        dict(result="scalar", yes_value_e4=10_000),
        dict(result=None, yes_value_e4=None, reason="withdrawn"),
        dict(final_value_raw=None),
        dict(final_value_raw="72"),
        dict(settled_at_ns=None),
        dict(settled_at_ns=T + S),
        dict(regime="other"),
        dict(event_ticker="E2"),
    ):
        with pytest.raises(ValueError, match="另立修订"):
            known_by([later(**bad), first], T)
        assert history([replace(later(**bad), revision=1, observation=0), first])[0] == first
    assert history([later(reason="tie"), first, first]) == (first, later(reason="tie"))
    skipped = [result(), result(1, at=T + S, final_value_raw="71"), result(2, at=T + 2 * S, settled_at_ns=T)]  # 隔一次观测才清空
    with pytest.raises(ValueError, match="另立修订"):
        history(skipped)


def test_only_a_time_marked_coarse_may_gain_precision_within_a_revision():
    """整秒的数值不能说明来源只给到秒，须由写入方按来源标明。"""
    row = lambda n, at, coarse=False, **kw: result(n, at=T + n * S, settled_at_ns=at, settled_at_coarse=coarse, **kw)  # noqa: E731
    for later in (row(1, T + S // 2), row(1, T), row(1, T, True)):  # 同一秒内的精确值；恰为整秒的精确值；仍只到秒
        assert history([later, row(0, T, True)])[-1] == later
    for a, b in (
        ((T, False), (T + S // 2, False)),  # 精确的整秒，同一秒内另一个精确值
        ((T, True), (T + S, False)),  # 不在同一秒
        ((T, True), (T + S, True)),
        ((T + S // 2, False), (T, True)),  # 精度倒退
        ((T, False), (T, True)),  # 数值相同也是倒退，否则下一次可再改写
    ):
        with pytest.raises(ValueError, match="另立修订"):
            history([row(0, *a), row(1, *b)])
        assert len(history([row(0, *a), row(0, *b, revision=1)])) == 2
    for bad in (dict(at=T + 1), dict(at=None)):
        with pytest.raises(ValueError, match="只到秒"):
            row(0, coarse=True, **bad)
    v3 = dict(tier="V3", available_at_ns=None, assumed_at_ns=T)
    for ours, theirs, agree in (((T, True), (T + 5, False), True), ((T + 5, False), (T, True), True), ((T, False), (T + 5, False), False), ((T, False), (T, False), True), ((T, True), (T + S, True), False)):
        rows = (row(0, *ours), replace(row(1, *theirs), **v3))
        for pair in (rows, (replace(rows[1], observation=0), replace(rows[0], observation=1))):
            if agree:
                assert history(pair) == pair
            else:
                with pytest.raises(ValueError, match="另立修订"):
                    history(pair)


def test_backfilled_rows_are_not_mixed_into_what_was_provably_known():
    """没有时间证据的补齐不要求有证据的下一次观测照抄，否则等于替它作证；内容仍不得相左。"""
    guess = result(1, tier="V3", at=None, assumed_at_ns=T, final_value_raw="71", settled_at_ns=T + 5)
    last = result(2, at=T + S, settled_at_ns=T, settled_at_coarse=True)
    rows = (result(), guess, last)
    assert history(rows) == rows and known_by(rows, T + S) == last
    for bad in (dict(final_value_raw="72"), dict(settled_at_ns=T + S), dict(result="no", yes_value_e4=0)):
        with pytest.raises(ValueError, match="另立修订"):
            history((*rows[:2], replace(last, **bad)))
    with pytest.raises(ValueError, match="更早"):
        history((*rows[:2], replace(last, available_at_ns=T - 1)))


def test_a_target_value_changes_only_with_a_new_revision():
    first = TargetRow("synthetic", ("station_day", "KNYC", "2030-01-07"), "daily_high", 0, "71", "degF", ("e",), "V1", T)
    for bad in (dict(value_raw="72"), dict(unit="degC")):
        with pytest.raises(ValueError, match="另立修订"):
            history([first, replace(first, observation=1, **bad)])
        assert len(history([first, replace(first, revision=1, **bad)])) == 2


def test_targets_of_one_entity_are_kept_apart_by_name():
    high = TargetRow("synthetic", ("station_day", "KNYC", "2030-01-07"), "daily_high", 0, "71", "degF", ("e",), "V1", T)
    low = replace(high, name="daily_low", value_raw="50")
    assert high.key != low.key and known_by([high], T) == high
    with pytest.raises(ValueError, match="同一个市场或目标"):
        history([high, low])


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
    assert (Coverage(expected=10, records=7).missing, Coverage(expected=10, records=7).surplus) == (3, 0)
    assert (Coverage(expected=10, records=12).missing, Coverage(expected=10, records=12).surplus) == (0, 2)


def test_snapshot_id_follows_inputs_and_not_their_order():
    m = Manifest("synthetic", "0" * 40, T, T + S, (source(), source(name="book")), (("a", "1" * 64), ("b", "2" * 64)), T, {"rules": "1"}, SET.feature_version, 7)
    assert replace(m, inputs=m.inputs[::-1], sources=m.sources[::-1]).snapshot_id == m.snapshot_id
    assert replace(m, inputs=m.inputs[:1]).snapshot_id != m.snapshot_id
    assert replace(m, commit="1" * 40).snapshot_id != m.snapshot_id


def test_a_stopped_target_is_its_own_revision_and_says_why():
    """停用与恢复各立一版：停用期间取值为空，恢复同值也能与停用之前分开。"""
    first = TargetRow("synthetic", ("station_day", "KNYC", "2030-01-07"), "daily_high", 0, "71", "degF", ("a",), "V1", T)
    stopped = replace(first, revision=1, value_raw=None, reason="label_withdrawn", evidence_ids=("b",), available_at_ns=T + 1)
    back = replace(first, revision=2, evidence_ids=("c",), available_at_ns=T + 2)
    assert [known_by([back, first, stopped], T + n) for n in (-1, 0, 1, 2)] == [None, first, stopped, back]
    for bad in ({"value_raw": None}, {"reason": "x"}, {"value_raw": None, "reason": " "}):
        with pytest.raises(ValueError):
            replace(first, **bad)
    with pytest.raises(ValueError, match="另立修订"):
        history([first, replace(stopped, revision=0, observation=1)])
