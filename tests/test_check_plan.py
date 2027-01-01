"""计划两张表的自检：矛盾、缺项与否定的批准要求都必须被查出。"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = "G5、G6，且须负责人单独批准"


@pytest.fixture
def found(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import check_g0

    def run(old="", new=""):
        text = (ROOT / "PLAN.md").read_text(encoding="utf-8")
        assert old in text
        monkeypatch.setattr(check_g0, "errors", [])
        check_g0.plan(text.replace(old, new, 1))
        return check_g0.errors

    return run


def test_plan_as_written_passes(found):
    assert found() == []


@pytest.mark.parametrize("old,new", [
    (GATE, "须负责人单独批准"),
    (GATE, "G5，且须负责人单独批准"),
    (GATE, "G6，且须负责人单独批准"),
    (GATE, "G5、G6，无需单独批准"),
    (GATE, "G5、G6，且无须负责人单独批准"),
    (GATE, "G5、G6"),
    ("| 单独批准 | G5 晋级且 G6 通过", "| 无需单独批准 | G5 晋级且 G6 通过"),
    ("| 单独批准 | G5 晋级且 G6 通过", "| 单独批准 | G6 通过"),
    ("| 不准备 | 不合入 |", "| 接口 | 逐 PR 审核 |"),
    ("| 逐 PR 审核 | G2、G3 |", "| 逐 PR 审核 | G3 |"),
    ("| G4 回放 | 5–8 | G2、G3 |", "| G4 回放 | 5–8 | G2、G5 |"),
    ("| G6 | 接口", "| G5 | 接口"),
    ("| G3 账户内核 | 4–6 |", "| G3 账户内核 |"),
    ("| 逐 PR 审核 | G2、G3 |", "| G2、G3 |"),
    ("| G4 回放 |", " | G4 回放 |"),
    ("| G4 回放 |", "|  G4 回放 |"),
    ("| G4 回放 |", "G4 回放 |"),
    ("| G7 资金试点", "| G8 其他 | 1 | G7 | — | — |\n| G7 资金试点"),
    ("| G7 | 不准备 |", "| G10 | 不准备 | 不合入 | G7 |\n| G7 | 不准备 |"),
], ids=["两项依赖都删", "只删G6", "只删G5", "无需批准", "无须批准", "缺批准", "阶段表无需批准", "阶段表缺依赖", "G7可先做", "两表不一致", "依赖更晚阶段", "编号重复", "阶段表缺列", "验收表缺列", "行首空格", "格内多空格", "缺行首竖线", "多一行", "多一行两位编号"])  # fmt: skip
def test_contradictions_are_reported(found, old, new):
    assert found(old, new)


def test_trailing_empty_column_is_reported(found):
    row = next(line for line in (ROOT / "PLAN.md").read_text(encoding="utf-8").splitlines() if line.startswith("| G4 回放 |"))
    assert found(row, row + "|") and found(row, row + " |")


@pytest.mark.parametrize("fake", ["G10", "G01", "G8", "G001"])
def test_dependency_must_name_a_real_stage(found, fake):
    """两张表同时把 G1 写成别的编号：两边一致，但没有这个阶段。"""
    text = (ROOT / "PLAN.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("| G2")]
    assert len(rows) == 2 and all("G1" in r for r in rows)
    start, end = text.index(rows[0]), text.index(rows[1]) + len(rows[1])
    assert found(text[start:end], text[start:end].replace(rows[0], rows[0].replace("G1", fake)).replace(rows[1], rows[1].replace("G1", fake))) == [f"PLAN.md 出现不存在的阶段编号 {fake}"]


@pytest.mark.parametrize("fake", ["G10", "G01"])
@pytest.mark.parametrize("which", [0, 1], ids=["阶段表", "合入与验收表"])
def test_fake_stage_in_one_table_is_reported(found, fake, which):
    row = [line for line in (ROOT / "PLAN.md").read_text(encoding="utf-8").splitlines() if line.startswith("| G2")][which]
    assert found(row, row.replace("G1", fake)) == [f"PLAN.md 出现不存在的阶段编号 {fake}"]
