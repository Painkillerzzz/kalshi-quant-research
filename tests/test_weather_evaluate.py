"""天气线同样本评估：分母、可见性、切分与真值。全部为合成数据。"""

import copy
import json
import math
import shutil
from collections import Counter
from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from kqr.book import build as books_build
from kqr.book.store import BookStore
from kqr.data.manifest import USES, License
from kqr.data.store import Dataset as Store
from kqr.data.vault import Vault, write_labels
from kqr.models.weather_high.day import STATIONS, climate_day
from kqr.research.registry import Registry
from kqr.weather import __main__ as cli
from kqr.weather import config, dataset, evaluate, labels, output, slices, sources, synthetic

DAY = 86_400 * 10**9
NAMES = ("model", "simple", "empirical", "rolling", "market_mid")


class World:
    def __init__(self, root):
        self.root, self.raw = root, root / "raw"
        assert cli.main(["synthetic", "--out", str(self.raw)]) == 0
        assert cli.main(["slices", *self.inputs, "--config", str(self.raw / "study.json"), "--commit", "test", "--out", str(root / "shared")]) == 0
        assert books_build.main(["--data-dir", str(self.raw / "market"), "--out", str(root / "books")]) == 0
        self.study = config.parse(synthetic.config())
        self.src = sources.load(self.raw / "weather", [self.raw / "catalog"], self.study, synthetic.approvals())
        self.books = BookStore(root / "books")
        _, self.vault = evaluate.opened(root / "shared", self.study, self.src, None)

    @property
    def inputs(self):
        return ["--weather-dir", str(self.raw / "weather"), "--catalog-dir", str(self.raw / "catalog")]

    def run(self, where, vault=None, books="given", change=lambda d: d):
        where.mkdir(exist_ok=True)
        plan = evaluate.parse(change(synthetic.evaluation()), self.study)
        with Registry(where / "registry.sqlite", sealed=where / "sealed") as registry:
            return evaluate.run(self.study, self.src, vault or self.vault, plan, registry, self.books if books == "given" else books, seed=0, code="test")

    def cli(self, out, *more, shared=None, config=None, registry=None, books=True):
        args = ["evaluate", "--shared", str(shared or self.root / "shared"), "--study", str(self.raw / "study.json"), *self.inputs, "--config", str(config or self.raw / "evaluation.json")]
        args += ["--registry", str(registry or out.parent / "registry"), "--out", str(out), *(["--books", str(self.root / "books")] if books else []), *more]
        return cli.main(args)

    def edited(self, root, edit):
        """改动过标签的标签库。"""
        rows, targets = labels.rows(self.study, self.src, dataset.collect(self.study, self.src))
        write_labels(root / "edited", [x for e in map(edit, rows) for x in (e if isinstance(e, list) else [e])], targets)
        return Vault(root / "edited", evaluate.forward(self.study, self.src)[1])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return World(tmp_path_factory.mktemp("evaluate"))


@pytest.fixture(scope="module")
def result(world, tmp_path_factory):
    report, rows = world.run(tmp_path_factory.mktemp("run"))
    return report, {r["trace_id"]: r for r in rows}


def exchanged(world, *groups):
    """对调这些站日中一个中了的分桶与一个没中的分桶。"""
    found = {}
    for i, r in world.vault._samples.items():
        if r.group_id in groups:
            for x in world.vault.labels((i,), 2**62)[i]:
                found.setdefault(r.group_id, {})[x.ticker] = x.result
    pair = {next(t for t, v in rows.items() if v == want) for rows in found.values() for want in ("yes", "no")}
    return lambda r: replace(r, result={"yes": "no", "no": "yes"}[r.result], yes_value_e4=10_000 - r.yes_value_e4) if r.ticker in pair else r


def key(station, day, hour):
    return f"synthetic/{station}/{day}/{hour:+03}h/forward"


# ---- 分母与同样本 ----


def test_every_expected_decision_stays_in_the_denominator(result):
    report, rows = result
    assert len(rows) == 2 * 6 * 5  # 两站、六个测试日、五个决策时刻
    for table in report["strata"].values():
        assert table["all"]["samples"] == 60
        for kind in ("station", "hour", "phase", "lead_h"):
            assert sum(v["samples"] for k, v in table.items() if k.startswith(f"{kind}:")) == 60
    assert report["temperature"]["samples"] == 60
    assert report["probability"]["universe"]["market_decisions"] == 60 * 6
    for m in report["probability"]["models"].values():
        assert m["scored"] + sum(m["skipped"].values()) + sum(report["probability"]["universe"]["not_scorable"].values()) == 360


def test_all_predictors_are_compared_on_the_same_decisions(result):
    report, rows = result
    common = [r for r in rows.values() if r["results"] and "scalar" not in r["results"].values() and all("p" in r["predictors"][n] for n in NAMES)]
    assert common and report["probability"]["events"]["common_scored"] == report["strata"]["with_market"]["all"]["common_scored"] == len(common)
    assert report["probability"]["universe"]["common_scored"] == 6 * len(common)
    assert {m["n"] for m in (x["brier"] for x in report["probability"]["models"].values())} == {5}  # 两城同日合为一块：八九个站日，五天


def test_scores_can_be_recomputed_from_the_sample_rows(result):
    """逐桶 Brier、整组对数损失与温度误差，由逐样本文件独立重算。"""
    report, rows = result
    common = [r for r in rows.values() if r["results"] and "scalar" not in r["results"].values() and all("p" in r["predictors"][n] for n in NAMES)]
    for n in NAMES:
        losses, briers = [], []
        for r in common:
            p = r["predictors"][n]["p"]
            normal = 1 - p["abnormal"]
            yes = [t for t, v in r["results"].items() if v == "yes"]
            losses.append(-math.log(max(p[yes[0]] / normal, 1e-6)))
            briers += [(p[t] / normal - (v == "yes")) ** 2 for t, v in r["results"].items()]
        row = report["strata"]["with_market"]["all"]["predictors"][n]
        assert row["event_log_loss"] == pytest.approx(sum(losses) / len(losses)) and row["bucket_brier"] == pytest.approx(sum(briers) / len(briers))
        assert report["probability"]["events"]["models"][n]["log_loss"]["mean"] == pytest.approx(row["event_log_loss"])
    numeric = [r for r in rows.values() if r["final_value"] and all("p" in r["predictors"][n] for n in NAMES[:-1])]
    for n in NAMES[:-1]:
        errors = [abs(Decimal(r["predictors"][n]["quantiles_f"]["0.5"]) - Decimal(r["final_value"])) for r in numeric]
        assert report["temperature"]["models"][n]["absolute_error"]["mean"] == pytest.approx(float(sum(errors) / len(errors)))


# ---- 真值 ----


def test_a_day_without_a_number_keeps_its_buckets_but_has_no_temperature_error(result):
    report, rows = result
    r = rows[key("KMDW", date(2030, 3, 9), 12)]
    assert r["final_value"] is None and r["final_missing"] == "no_numeric_value" and Counter(r["results"].values()) == {"no": 5, "yes": 1}
    assert report["temperature"]["without_truth"] == {"abnormal_settlement": 5, "label_incomplete": 10, "no_numeric_value": 5}


def test_the_exchange_value_not_the_proxy_is_the_truth(result):
    """当天观测代理低两度。"""
    r = result[1][key("KNYC", date(2030, 3, 9), 18)]
    assert r["final_value"] == str(synthetic.final_f("KNYC", date(2030, 3, 9)))


def test_abnormal_days_are_counted_but_not_scored(result):
    report, rows = result
    assert set(rows[key("KNYC", date(2030, 3, 8), 6)]["results"].values()) == {"scalar"}
    assert report["probability"]["models"]["model"]["skipped"]["abnormal_settlement"] == 5 * 6


# ---- 市场中价 ----


def test_market_mid_is_the_normalised_midpoint_of_visible_quotes(result):
    day = date(2030, 3, 9)
    r, quotes = result[1][key("KNYC", day, 12)], synthetic.quotes("KNYC", day, 12)
    total = sum(a + b for a, b in quotes.values())
    for t, (bid, ask) in quotes.items():
        assert r["predictors"]["market_mid"]["p"][t] == pytest.approx((bid + ask) / total)
    for q in r["quotes"]:
        bid, ask = quotes[q["ticker"]]
        assert (q["bid_e4"], q["ask_e4"]) == (bid * 100 or None, ask * 100 if ask < 100 else None) and q["changed_at_ns"] <= r["decision_ns"]


@pytest.mark.parametrize("where,reason", [
    (("KMDW", date(2030, 3, 7), 12), "invalid_book:connection_closed"),
    (("KNYC", date(2030, 3, 7), 15), "invalid_book:connection_closed"),
    (("KNYC", date(2030, 3, 11), 6), "invalid_book:connection_closed"),  # 报价晚到三十秒，当时只知道上一次订阅已断开
    (("KNYC", date(2030, 3, 9), 6), "wide_spread"),
])  # fmt: skip
def test_missing_late_and_wide_quotes_abstain(result, where, reason):
    r = result[1][key(*where)]
    assert r["predictors"]["market_mid"] == {"abstained": reason} and "p" in r["predictors"]["simple"]


def test_stale_quotes_abstain(world, tmp_path):
    def strict_age(d):
        d["params"]["market_max_age_s"] = "10"
        next(a for a in d["experiment"]["grid"] if a["name"] == "market_max_age_s")["values"] = ["10"]
        return d

    report, _ = world.run(tmp_path, change=strict_age)
    assert report["probability"]["models"]["market_mid"]["skipped"]["abstained:stale"] > 0 and report["strata"]["with_market"]["all"]["predictors"]["market_mid"]["answered"] == 0


def test_without_books_the_comparison_is_insufficient_not_zero(world, tmp_path):
    report, rows = world.run(tmp_path, books=None)
    assert not evaluate.sufficient(report) and {r["predictors"]["market_mid"]["abstained"] for r in rows if r["predictors"]} == {"no_book_data"}
    assert report["strata"]["with_market"]["all"]["predictors"]["model"]["event_log_loss"] is None
    assert report["strata"]["without_market"]["all"]["common_scored"] > 0  # 模型之间仍可比较


# ---- 不看未来 ----


def test_test_labels_do_not_reach_the_predictions(world, result, tmp_path):
    """对调测试日的结果，预测一项不变，只有分数变。"""
    vault = world.edited(tmp_path, exchanged(world, "KNYC/2030-03-11", "KMDW/2030-03-11"))
    report, rows = world.run(tmp_path, vault=vault)
    assert all(r["predictors"] == result[1][r["trace_id"]]["predictors"] for r in rows)
    assert report["probability"]["models"]["model"]["brier"] != result[0]["probability"]["models"]["model"]["brier"]


def test_models_are_fitted_at_the_end_of_each_training_window(world, result):
    split = synthetic.evaluation()["experiment"]["split"]
    for r in result[1].values():
        cutoff = split["start_ns"] + split["train_ns"] + r["fold"] * split["step_ns"]
        assert all(p["fit_ns"] == cutoff < r["decision_ns"] for p in r["predictors"].values() if "p" in p)
    used = {}
    for r in result[1].values():
        used[r["fold"]] = max([used.get(r["fold"], 0), *(p["training_samples"] for p in r["predictors"].values() if "p" in p)])
    assert used[0] < used[1] < used[2]
    fits = result[0]["training"]
    assert {(f["fold"], f["station"]) for f in fits} == {(n, s) for n in range(3) for s in ("KNYC", "KMDW")} and all(f["labelled_samples"] and set(f["days"]) <= {"labelled", "unlabelled"} and f["stopped_days"] == f["stopped_share"] == 0 for f in fits)
    for f in fits:
        assert f["learned_days"]["simple"] == 0 < f["learned_days"]["rolling"] <= f["days"]["labelled"]
    for r in result[1].values():
        assert all(0 <= p["used_errors"] <= p["used_days"] for n, p in r["predictors"].items() if "p" in p and n != "market_mid")


def test_training_labels_must_match_the_records(world, tmp_path):
    with pytest.raises(ValueError, match="训练标签"):
        world.run(tmp_path, vault=world.edited(tmp_path, exchanged(world, "KNYC/2030-02-25")))



def test_station_days_stopped_by_an_unusable_settlement_are_reported_apart(world, result, tmp_path):
    """训练段内一个站日随后收到存不下的更正：它退出训练，占比单列，不与尚无标签混在一起；分母不变。"""
    day = date(2030, 2, 25)
    row, at = synthetic.markets("KNYC", day, 0)[2], climate_day(STATIONS["KNYC"], day)[0] + 40 * DAY // 24
    page = synthetic._page("/markets", {"markets": [{**row, "updated_time": synthetic._iso(at), "status": "finalized", "result": "scalar", "settlement_value_dollars": "0.333333", "expiration_value": ""}], "cursor": ""}, series_ticker="SYNHIGHNY")
    synthetic._write(tmp_path / "later", "later", [(at, page)])
    src = sources.load(world.raw / "weather", [world.raw / "catalog", tmp_path / "later"], world.study, synthetic.approvals())
    write_labels(tmp_path / "labels", *labels.rows(world.study, src, dataset.collect(world.study, src)))
    plan = evaluate.parse(synthetic.evaluation(), world.study)
    with Registry(tmp_path / "registry.sqlite", sealed=tmp_path / "sealed") as registry:
        report, _ = evaluate.run(world.study, src, Vault(tmp_path / "labels", evaluate.forward(world.study, src)[1]), plan, registry, None, seed=0, code="test")
    plain = {(f["fold"], f["station"]): f for f in result[0]["training"]}
    for f in report["training"]:
        was, total = plain[f["fold"], f["station"]], sum(f["days"].values())
        assert total == sum(was["days"].values()) and f["stopped_share"] == f["stopped_days"] / total
        assert f["days"].get("label_invalid", 0) == f["stopped_days"] and f["days"]["labelled"] == was["days"]["labelled"] - f["stopped_days"]
    assert [f["stopped_days"] for f in sorted(report["training"], key=lambda f: (f["station"], f["fold"]))][:4] == [0, 0, 0, 1]  # 前三轮为芝加哥，第四个是纽约首轮


def test_three_kinds_of_missing_truth_are_counted_apart(world, result, tmp_path):
    """一个站日有过数值后被撤，一个从公布起就存不下，一个尚未公布：原因各不相同，分母不变。"""
    def page(day, place, hours, **edit):
        at = climate_day(STATIONS["KNYC"], day)[0] + hours * DAY // 24
        row = {**synthetic.markets("KNYC", day, 0)[place], "updated_time": synthetic._iso(at), "expiration_value": "", **edit}
        return at, synthetic._page("/markets", {"markets": [row], "cursor": ""}, series_ticker="SYNHIGHNY")

    withdrawn, never = date(2030, 3, 10), date(2030, 3, 12)
    synthetic._write(tmp_path / "later", "later", [
        page(withdrawn, 2, 40, status="active", result=""), page(never, 2, 30, status="finalized", result="scalar", settlement_value_dollars="0.333333"),
    ])  # fmt: skip
    src = sources.load(world.raw / "weather", [world.raw / "catalog", tmp_path / "later"], world.study, synthetic.approvals())
    write_labels(tmp_path / "labels", *labels.rows(world.study, src, dataset.collect(world.study, src)))
    plan = evaluate.parse(synthetic.evaluation(), world.study)
    with Registry(tmp_path / "registry.sqlite", sealed=tmp_path / "sealed") as registry:
        report, _ = evaluate.run(world.study, src, Vault(tmp_path / "labels", evaluate.forward(world.study, src)[1]), plan, registry, None, seed=0, code="test")
    was, now = result[0]["temperature"], report["temperature"]
    assert now["samples"] == was["samples"] and now["without_truth"]["label_withdrawn"] == 5 and now["without_truth"]["never_valid:label_value_finer_than_stored"] == 5
    assert now["without_truth"]["label_incomplete"] == was["without_truth"]["label_incomplete"] - 5 > 0


@pytest.mark.parametrize("offset", [-1, 0])
def test_an_amendment_at_the_cutoff_is_not_taken_for_a_mismatch(world, tmp_path, result, offset):
    """开发集的截止含当刻，拟合不含。恰在截止到达的更正两边读到的版本不同，不是记录不符；早 1 纳秒到的才是。"""
    split, swap = synthetic.evaluation()["experiment"]["split"], exchanged(world, "KNYC/2030-02-25")
    last = split["start_ns"] + split["train_ns"] + 2 * split["step_ns"]
    vault = world.edited(tmp_path, lambda r: [r, replace(s, revision=r.revision + 1, available_at_ns=last + offset)] if (s := swap(r)) != r else r)
    if offset:
        with pytest.raises(ValueError, match="训练标签"):
            world.run(tmp_path, vault=vault)
    else:
        assert [x["predictors"]["rolling"] for x in world.run(tmp_path, vault=vault)[1]] == [x["predictors"]["rolling"] for x in result[1].values()]


def test_labels_without_time_evidence_are_not_scored(world, tmp_path):
    event = next(r.event_tickers[0] for r in world.vault._samples.values() if r.group_id == "KNYC/2030-03-10" and r.event_tickers)

    def unproven(r):
        return replace(r, tier="V3", assumed_at_ns=r.available_at_ns, available_at_ns=None) if r.event_ticker == event else r

    vault = world.edited(tmp_path, unproven)
    vault._targets = {k: v for k, v in vault._targets.items() if k[1][1:] != ("KNYC", "2030-03-10")}
    report, rows = world.run(tmp_path, vault=vault)
    assert report["temperature"]["without_truth"]["label_without_time_evidence"] == 5
    assert all(r["results"] is None for r in rows if r["group_id"] == "KNYC/2030-03-10")


def test_backfilled_runs_are_left_out_and_counted(result):
    assert result[0]["not_evaluated"]["exploratory_samples"] > 0 and all(i.endswith("/forward") for i in result[1])


# ---- 切分与登记 ----


@pytest.mark.parametrize("name,change,message", [
    ("embargo_ns", -DAY // 2, "整天"),
    ("end_ns", -DAY // 24, "整天"),
])  # fmt: skip
def test_windows_must_be_whole_days(world, tmp_path, name, change, message):
    def edit(d):
        d["experiment"]["split"][name] += change
        return d

    with pytest.raises(ValueError, match=message):
        world.run(tmp_path, change=edit)


def test_a_boundary_between_the_two_first_decisions_is_refused(world, tmp_path):
    """纽约首次决策在 23:00 UTC，芝加哥在次日 00:00。各段从零点起时两城同一天会分开。"""
    def midnight(d):
        for k in ("start_ns", "end_ns", "blind_start_ns", "blind_end_ns"):
            d["experiment"]["split"][k] += 2 * DAY // 24
        return d

    with pytest.raises(ValueError, match="不同的段"):
        world.run(tmp_path, change=midnight)


def test_both_cities_are_resampled_by_climate_day(world, result, tmp_path):
    """首次决策分处 UTC 零点两侧，归日不受重采样偏移影响。"""
    def shifted(d):
        d["experiment"]["resampling"]["day_offset_ns"] = 22 * DAY // 24
        return d

    other, _ = world.run(tmp_path, change=shifted)
    for r in (result[0], other):
        assert r["probability"]["universe"]["days"] == r["temperature"]["days"] == 5
    assert other["probability"]["models"]["model"]["brier"] == result[0]["probability"]["models"]["model"]["brier"]


@pytest.mark.parametrize("edit", [
    lambda d: d["params"].update(kind="rolling"),  # 不在登记的网格内
    lambda d: d["params"].pop("market_max_spread"),
    lambda d: d["experiment"].update(baselines=["no_trade", "random_walk"]),
    lambda d: d["experiment"]["scope"].update(series=["SYNHIGHNY"]),
    lambda d: d.update(extra=1),
])  # fmt: skip
def test_unregistered_or_incomplete_settings_are_refused(world, edit):
    d = copy.deepcopy(synthetic.evaluation())
    edit(d)
    with pytest.raises(ValueError):
        evaluate.parse(d, world.study)


def test_blind_days_are_neither_answered_nor_reported(world, tmp_path):
    def early(d):
        x = d["experiment"]["split"]
        x["end_ns"] -= 2 * DAY
        x["blind_start_ns"] -= 2 * DAY
        return d

    report, rows = world.run(tmp_path, change=early)
    assert max(r["group_id"][-10:] for r in rows) == "2030-03-10" and report["probability"]["withheld"]


# ---- 没有映射的真实合约 ----


def test_unmapped_contracts_give_insufficient_evidence(world, tmp_path):
    src = sources.load(world.raw / "weather", [world.raw / "catalog"], world.study, ())
    _, rows, _ = evaluate.forward(world.study, src)
    write_labels(tmp_path / "labels", *labels.rows(world.study, src, dataset.collect(world.study, src)))
    plan = evaluate.parse(synthetic.evaluation(), world.study)
    with Registry(tmp_path / "registry.sqlite", sealed=tmp_path / "sealed") as registry:
        report, rows = evaluate.run(world.study, src, Vault(tmp_path / "labels", rows), plan, registry, world.books, seed=0, code="test")
    assert not evaluate.sufficient(report) and len(rows) == 60 and {r["excluded"] for r in rows} == {"contract_needs_mapping"}
    assert report["probability"]["universe"]["market_decisions"] == 360 and report["temperature"]["common_scored"] == 0


# ---- 命令 ----


def test_the_command_is_reproducible_and_counts_attempts_once(world, tmp_path):
    assert world.cli(tmp_path / "a") == 0 and world.cli(tmp_path / "b") == 0
    a, b = (json.loads((tmp_path / x / "report.json").read_text()) for x in "ab")
    assert a["probability"]["attempts"] == b["probability"]["attempts"] == 1
    assert (tmp_path / "a/samples.jsonl").read_bytes() == (tmp_path / "b/samples.jsonl").read_bytes()
    for r in (a, b):  # 登记库的序号随运行次数增加，其余逐字相同
        r["probability"].pop("registry_head")
        for f in r["probability"]["folds"]:
            f.pop("attempt")
    assert a == b


def test_exit_codes(world, tmp_path, capsys):
    assert world.cli(tmp_path / "no-books", books=False) == 3 and (tmp_path / "no-books/report.json").exists()
    assert world.cli(tmp_path / "no-books") == 2  # 不覆盖
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert world.cli(tmp_path / "bad", config=bad) == 2 and not (tmp_path / "bad").exists()
    assert "评估配置" in capsys.readouterr().err


def test_a_dataset_from_other_code_input_or_labels_is_refused(world, tmp_path, monkeypatch, capsys):
    less = sources.load(world.raw / "weather", [world.raw / "catalog"], world.study, ())
    with pytest.raises(sources.InputRejected, match="重新生成"):
        evaluate.opened(world.root / "shared", world.study, less, None)
    shutil.copytree(world.root / "shared", tmp_path / "shared")
    shutil.rmtree(tmp_path / "shared/labels")
    made, targets = labels.rows(world.study, world.src, dataset.collect(world.study, world.src))
    write_labels(tmp_path / "shared/labels", made, targets[1:])
    assert world.cli(tmp_path / "x", shared=tmp_path / "shared") == 2 and "targets" in capsys.readouterr().err
    (tmp_path / "shared/dataset/manifest.json").write_text("{}")
    assert world.cli(tmp_path / "x", shared=tmp_path / "shared") == 2
    monkeypatch.setattr(slices, "code_sha256", lambda *a: "other")
    assert world.cli(tmp_path / "x") == 2 and "重新生成" in capsys.readouterr().err and not (tmp_path / "x").exists()


def test_fitting_needs_a_training_licence(world):
    now = {n: License(**dict.fromkeys(USES, "allowed"), basis="测试") for n in slices.SOURCES}
    evaluate.opened(world.root / "shared", world.study, world.src, lambda: now)
    now["observation"] = License("allowed", "allowed", "allowed", "unknown", "denied", "denied", "测试")
    with pytest.raises(sources.InputRejected, match="训练"):
        evaluate.opened(world.root / "shared", world.study, world.src, lambda: now)


def test_samples_use_the_shared_key(world, result):
    shared = {r.sample.sample_id for r in Store(world.root / "shared/dataset").universe()}
    assert {r["sample_id"] for r in result[1].values()} < shared


def test_real_registries_stay_out_of_git(tmp_path):
    (tmp_path / ".git").mkdir()
    with pytest.raises(sources.InputRejected):
        output.outside_git(tmp_path / "registry", "prod")
    output.outside_git(tmp_path / "registry", "synthetic")
