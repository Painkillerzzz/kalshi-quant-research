"""量盘口库冷查与热查的读盘开销，离线只读运行。输出只有字节数、毫秒数、份数与摘要，不含市场代码、价格或时刻。

用法：python tools/bench_book_reads.py --books <盘口库> [--markets 8] [--instants 60]
市场共用按小时分的文件，每次读盘都把文件整个读入核对，所以同一文件可能随市场数反复读。取市场最多的一个小时，在其中均匀取若干时刻，查盘口、逐笔与逐笔覆盖。
- single  一个市场冷查，再把同样的查询重复一遍。
- multi   同一小时的多个市场依次冷查，再重复一遍。
两种各用一个新进程，内存峰值互不影响。read_bytes 为查询期间经核对读入的文件字节，distinct_bytes 为其中不同文件的字节，打开时的逐份核对另计为 open_ms。
耗时受系统文件缓存影响，cold 指本进程没有读过，不是清空了系统缓存。

退出码：0 热查没有再读盘且答案不变，单独查与一起查的答案相同；3 有一项不符；1 输入不可用。
"""

import argparse
import json
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.book.store import BookStore  # noqa: E402
from kqr.book.tables import HOUR_NS  # noqa: E402
from kqr.core.canonical import digest  # noqa: E402


CHILD = "one-scenario"


class Counted(BookStore):
    def __init__(self, root: Path):
        self.reads = Counter()
        super().__init__(root)

    def _part(self, name, *rest):
        self.reads[name] += 1
        return super()._part(name, *rest)


def busiest(markets: dict[str, list[str]], limit: int) -> tuple[int, list[str]]:
    """盘口状态最多市场共有的一个小时，及其中的市场。同样多的取最早。"""
    hours = {}
    for market, parts in markets.items():
        for p in parts:
            table, *_, day, hour = p.split("/") if p.count("/") == 3 else (None, None, None)
            if table == "book_states":
                hours.setdefault(int(day[4:]) * 24 + int(hour[5:]), set()).add(market)
    if not hours:
        raise ValueError("库中没有盘口状态")
    hour = min(hours, key=lambda h: (-len(hours[h]), h))
    return hour * HOUR_NS, sorted(hours[hour])[:limit]


def ask(store: Counted, markets: list[str], instants: list[int]) -> tuple[dict, list[str]]:
    store.reads.clear()
    began, answers = time.perf_counter(), []
    for m in markets:
        entity = (store.environment, "book", m)
        answers.append(digest([repr((store.as_of(entity, t, max_age_ns=None), store.trades_as_of(m, t, since_ns=instants[0]), store.trade_coverage_as_of(m, t))) for t in instants]))
    sizes = {n: (store.root / n).stat().st_size for n in store.reads}
    return {
        "ms": round((time.perf_counter() - began) * 1000), "file_reads": store.reads.total(), "distinct_files": len(sizes),
        "read_bytes": sum(sizes[n] * k for n, k in store.reads.items()), "distinct_bytes": sum(sizes.values()),
    }, answers  # fmt: skip


def peak() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def scenario(root: Path, markets: list[str], instants: list[int]) -> tuple[dict, list[str]]:
    began = time.perf_counter()
    store = Counted(root)
    out = {"markets": len(markets), "open_ms": round((time.perf_counter() - began) * 1000), "peak_rss_bytes_opened": peak()}
    out["cold"], first = ask(store, markets, instants)
    out["hot"], again = ask(store, markets, instants)
    return out | {"peak_rss_bytes": peak(), "answers_sha256": digest(first), "hot_same": first == again}, first


def separately(*task) -> tuple[dict, list[str]]:
    """在新进程里跑一种情形，内存峰值只属于它。"""
    done = subprocess.run([sys.executable, "-B", __file__, CHILD], input=json.dumps(task, default=str), capture_output=True, text=True)
    if done.returncode:
        raise subprocess.CalledProcessError(done.returncode, CHILD)
    return json.loads(done.stdout)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--books", type=Path, required=True)
    p.add_argument("--markets", type=int, default=8)
    p.add_argument("--instants", type=int, default=60)
    a = p.parse_args(argv)
    if min(a.markets, a.instants) < 1:
        p.error("市场数与时刻数须为正")
    try:
        manifest = json.loads((a.books / "manifest.json").read_text())
        start, markets = busiest(manifest["markets"], a.markets)
        instants = [start + HOUR_NS * (i + 1) // a.instants - 1 for i in range(a.instants)]
        single, alone = separately(a.books, markets[:1], instants)
        multi, together = separately(a.books, markets, instants)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as e:
        print(f"输入不可用: {type(e).__name__}", file=sys.stderr)
        return 1
    sizes = [(a.books / f).stat().st_size for f in manifest["files"]]
    ok = alone[0] == together[0] and all(s["hot_same"] and s["hot"]["file_reads"] == 0 for s in (single, multi))
    out = {"books_sha256": manifest["books_sha256"], "files": len(sizes), "files_bytes": sum(sizes), "largest_file_bytes": max(sizes), "instants": a.instants, "single": single, "multi": multi, "as_expected": ok}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if ok else 3


if __name__ == "__main__":
    if sys.argv[1:] == [CHILD]:
        print(json.dumps(scenario(*json.load(sys.stdin))))
        raise SystemExit(0)
    raise SystemExit(main())
