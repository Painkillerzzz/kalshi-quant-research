"""读盘开销的度量：数得对，且不泄露市场代码。"""

import importlib.util
import json
from pathlib import Path

from test_book import M1, M2, Books, S, store  # noqa: F401

spec = importlib.util.spec_from_file_location("bench_book_reads", Path(__file__).parents[1] / "tools/bench_book_reads.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def library(store):  # noqa: F811
    t = Books().open(0)
    for i, m in enumerate((M1, M2)):
        t.snap(1 + i, 1 + i, m=m)
    t.trade(6, "a", 1)
    return store(t).root


def test_shared_files_are_counted_once_per_read(store):  # noqa: F811
    root = library(store)
    start, markets = tool.busiest(json.loads((root / "manifest.json").read_text())["markets"], 8)
    assert markets == sorted((M1, M2))
    instants = [start + 20 * S, start + 30 * S]
    one, alone = tool.scenario(root, markets[:1], instants)
    two, both = tool.scenario(root, markets, instants)
    assert alone[0] == both[0] != both[1]
    assert one["hot"]["file_reads"] == two["hot"]["file_reads"] == 0 and one["hot_same"] and two["hot_same"]
    assert one["cold"]["read_bytes"] == one["cold"]["distinct_bytes"] > 0
    assert two["cold"]["read_bytes"] > two["cold"]["distinct_bytes"] >= one["cold"]["distinct_bytes"]  # 共用的文件各读一遍


def test_the_report_names_no_market(store, capsys):  # noqa: F811
    assert tool.main(["--books", str(library(store)), "--instants", "2"]) == 0
    text = capsys.readouterr().out
    assert json.loads(text)["as_expected"] and M1 not in text and M2 not in text


def test_an_unusable_library_is_refused(tmp_path):
    assert tool.main(["--books", str(tmp_path)]) == 1
