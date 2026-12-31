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
