"""量盘口库冷查与热查的读盘开销，离线只读运行。输出只有字节数、毫秒数、份数与摘要，不含市场代码、价格或时刻。

用法：python tools/bench_book_reads.py --books <盘口库> [--markets 8] [--instants 60] [--repeat 3] [--timeout 900]
市场共用按小时分的文件，每次读盘都把文件整个读入核对，所以同一文件可能随市场数反复读。取市场最多的一个小时，在其中均匀取若干时刻，查盘口、逐笔与逐笔覆盖。
选中的市场首次加载会读入它们各小时的文件，不限于这一个小时。
- single  一个市场冷查，再把同样的查询重复一遍。
- multi   同一小时的多个市场依次冷查，再重复一遍。
两种各跑 --repeat 遍，每遍一个新进程，内存峰值互不影响；耗时与内存逐遍列出。read_bytes 为查询期间每次读入的整个文件大小之和，不是磁盘实际流量，distinct_bytes 为其中不同文件的字节，打开时的逐份核对另计为 open_ms。
耗时含整理与摘要答案，并受系统文件缓存影响，cold 指本进程没有读过，不是清空了系统缓存。

每个进程报出自己核验过的库摘要，跑完后再把全库逐份核对一次并从中统计大小；有一处与开始时的清单不同，即说明运行期间库变了，不出报告。读库的每一步都在子进程里做，--timeout 是每个子进程的时限，到时即终止并回收；不是普通文件的成员一律拒绝。失败时只报第几遍、哪种情形与异常类型。请对固定的只读副本运行，代码提交号由运行者另记。

退出码：0 热查没有再读盘且答案不变，单独查与一起查的答案相同，各遍的读取与答案一致；3 有一项不符；1 输入不可用、运行期间变了或超时。
"""

import argparse
import json
import platform
import resource
import stat
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.book.store import BookStore, StoreInvalid  # noqa: E402
from kqr.book.tables import HOUR_NS  # noqa: E402
from kqr.core.canonical import digest  # noqa: E402


CHILD = "one-step"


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
    out = {"books_sha256": store.manifest["books_sha256"], "markets": len(markets), "open_ms": round((time.perf_counter() - began) * 1000), "peak_rss_bytes_opened": peak()}
    out["cold"], first = ask(store, markets, instants)
    out["hot"], again = ask(store, markets, instants)
    return out | {"peak_rss_bytes": peak(), "answers_sha256": digest(first), "hot_same": first == again}, first


def plain(root: Path, names: list[str]) -> None:
    """只收普通文件。管道、设备之类打开时可能一直等。"""
    if not all(stat.S_ISREG((root / n).lstat().st_mode) for n in names):
        raise StoreInvalid("库里有不是普通文件的成员")


def opening(root: Path, limit: int) -> dict:
    """选定市场与小时。此处只读清单，逐份核对由各情形自己做。"""
    plain(root, ["manifest.json"])
    manifest = json.loads((root / "manifest.json").read_text())
    plain(root, manifest["files"])
    start, markets = busiest(manifest["markets"], limit)
    return {"books_sha256": manifest["books_sha256"], "start_ns": start, "markets": markets}


def closing(root: Path) -> dict:
    """再逐份核对全库，并从中统计大小。"""
    plain(root, ["manifest.json"])
    plain(root, json.loads((root / "manifest.json").read_text())["files"])
    manifest = BookStore(root).manifest
    return {"books_sha256": manifest["books_sha256"], "sizes": [(root / f).stat().st_size for f in manifest["files"]]}


class Failed(Exception):
    """一次运行失败。说明里只有阶段与异常类型，不含路径。"""


def separately(step: str, root: Path, *rest, timeout: float, stage: str):
    """读库的每一步都在新进程里做，内存峰值只属于它。到时未完即终止并回收。"""
    try:
        done = subprocess.run([sys.executable, "-B", __file__, CHILD], input=json.dumps((step, str(root), *rest)), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise Failed(f"{stage}，超过 {timeout:g} 秒") from None
    if done.returncode:
        said = done.stderr.strip()
        raise Failed(f"{stage}，{said if said.isidentifier() else f'退出码 {done.returncode}'}")
    return json.loads(done.stdout)


VARY = {"ms", "open_ms", "peak_rss_bytes", "peak_rss_bytes_opened"}


def together(runs: list[dict]) -> dict:
    """耗时与内存逐遍列出，其余各遍须相同，不同即报 None。"""
    out = {}
    for k in runs[0]:
        seen = [x[k] for x in runs]
        out[k] = together(seen) if isinstance(seen[0], dict) else seen if k in VARY else seen[0] if all(v == seen[0] for v in seen) else None
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--books", type=Path, required=True)
    p.add_argument("--markets", type=int, default=8)
    p.add_argument("--instants", type=int, default=60)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--timeout", type=float, default=900, help="每个子进程至多几秒")
    a = p.parse_args(argv)
    if min(a.markets, a.instants, a.repeat) < 1 or not 0 < a.timeout < float("inf"):
        p.error("市场数、时刻数、遍数与时限须为正")
    try:
        run = lambda stage, step, *rest: separately(step, a.books, *rest, timeout=a.timeout, stage=stage)  # noqa: E731
        before = run("开始", "opening", a.markets)
        start, markets = before["start_ns"], before["markets"]
        instants = [start + HOUR_NS * (i + 1) // a.instants - 1 for i in range(a.instants)]
        runs = [(run(f"第 {n} 遍 single", "scenario", markets[:1], instants), run(f"第 {n} 遍 multi", "scenario", markets, instants)) for n in range(1, a.repeat + 1)]
        after = run("末尾核对", "closing")
        if {before["books_sha256"], *(s["books_sha256"] for pair in runs for s, _ in pair)} != {after["books_sha256"]}:
            raise Failed("运行期间库变了")
    except Failed as e:
        print(f"输入不可用: {e}", file=sys.stderr)
        return 1
    sizes = after["sizes"]
    single, multi = (together([pair[i][0] for pair in runs]) for i in (0, 1))
    ok = all(one[1][0] == many[1][0] for one, many in runs) and all(s["hot_same"] and s["answers_sha256"] and s["hot"]["file_reads"] == 0 and None not in s["cold"].values() for s in (single, multi))
    made = {"python": platform.python_version(), "pyarrow": pa.__version__, "system": platform.system(), "machine": platform.machine()}
    out = {"books_sha256": after["books_sha256"], "files": len(sizes), "files_bytes": sum(sizes), "largest_file_bytes": max(sizes), "instants": a.instants, "repeat": a.repeat, "environment": made, "single": single, "multi": multi, "as_expected": ok}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if ok else 3


if __name__ == "__main__":
    if sys.argv[1:] == [CHILD]:
        try:
            step, root, *rest = json.load(sys.stdin)
            print(json.dumps({"opening": opening, "scenario": scenario, "closing": closing}[step](Path(root), *rest)))
        except Exception as e:  # 只交出类型，文字里可能有路径
            sys.exit(type(e).__name__)
        raise SystemExit(0)
    raise SystemExit(main())
