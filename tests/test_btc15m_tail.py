"""测试段末尾只等结算的一小时。单独一个文件，好与其他完整对照并行。全部为合成数据。"""

import json

from kqr.samples.btc15m import desk, develop, synthetic
from kqr.samples.btc15m.__main__ import make


def test_decisions_in_the_settlement_tail_are_left_out_of_both_experiments(tmp_path, monkeypatch):
    """BTC-153-02：每天只有 UTC 23:00 之后的四个刻钟。测试末日的 28 个时点晚于回放的最后决策，两个实验都不得使用，且都留在分母。"""
    monkeypatch.setattr(develop, "PARAMS", develop.PARAMS | {"paths": "20"})
    monkeypatch.setattr(desk, "PREDICTORS", desk.PREDICTORS[:1])
    params = {"days": 14, "quarters": 4, "scenarios": ("normal",), "start_s": synthetic.START_S // 86_400 * 86_400 + 23 * 3_600}
    make(tmp_path / "data", **params)
    report = develop.run(tmp_path / "data", tmp_path / "out", world=synthetic.world(**params))
    x = json.loads((tmp_path / "out/scorer/execution.json").read_text())
    assert report["universe"]["planned"] == 2 * 2 * 28 and report["universe"]["not_scorable"] == {"excluded:settlement_tail": 2 * 28}
    assert all(r["samples"]["excluded:settlement_tail"] == 28 and sum(r["samples"].values()) == 56 for r in x["runs"])
    assert [(f["planned"], f["decidable"], f["excluded"]) for f in x["scope"]] == [(56, 28, {"settlement_tail": 28})] * 2
