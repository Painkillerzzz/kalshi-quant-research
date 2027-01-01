"""整条回放的耗时与内存峰值，只用合成数据，不联网。

用法：python tools/bench_replay.py [--hours 24] [--rate 10] [--markets 1] [--every 1]
每个市场每秒 --rate 次盘口变化、两侧合计 60 档，每 --every 秒决策一次，每分钟在首个市场吃单一次。建库与回放各用一个新进程，内存峰值互不影响。
量的是 `replay_from_books` 全程：打开标准层、裁窗、逐条撮合、策略查询、账本、运行记录与同源记录。
不含：合约目录的规则查询（撮合用固定规则）、费率查询、正式账户的落盘、策略自己的计算、之后的研究导出。合成盘口不代表真实行情的分布。
"""

import argparse
import json
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
S = 10**9


def names(count: int) -> list[str]:
    return ["KXSYN-A", *(f"KXSYN-{n}" for n in range(1, count))]


def build(root: Path, hours: float, rate: int, markets: int, every: int) -> dict:
    from test_book import EVIDENCE, Books, write_books

    levels = {side: [[f"{(top - k) / 100:.4f}", "100.00"] for k in range(30)] for side, top in (("yes", 50), ("no", 45))}
    tape, seq = Books().open(0.05, markets=names(markets)), 0
    for m in names(markets):
        tape.snap(0.1, seq := seq + 1, m, levels=levels)
    for k in range(int(hours * 3600 * rate)):
        for m in names(markets):
            tape.delta(1 + k / rate, seq := seq + 1, m, d="1.00" if k % 2 == 0 else "-1.00", price="0.3500")
    write_books(tape.rows, root, (), {"evidence_sha256": EVIDENCE})
    return {}


def run(root: Path, hours: float, rate: int, markets: int, every: int) -> dict:
    from test_replay_chain import ENV, MS, RULES, LedgerAccount, intent

    from kqr.book.store import BookStore
    from kqr.replay.api import Decision, LatencyModel, TiePolicy
    from kqr.replay.engine import ReplayConfig
    from kqr.replay.provenance import replay_from_books
    from kqr.sim.evidence import Grade
    from kqr.sim.venue import SimVenue

    class Minutely:
        """每次决策查询全部市场的盘口，每分钟下一单。"""

        strategy_id, version, config = "bench", "1", {}

        def decide(self, clock, state, account, params):
            for m in names(markets):
                state.as_of((ENV, "book", m), max_age_ns=None)
            at = clock.now_ns
            if at % (60 * S):
                return Decision.abstain("wait")
            return Decision((replace(intent(f"i{at // S}", 1), limit_yes_e4=5600, decided_at_ns=at, valid_until_ns=at + 5 * S),))

    end = int(hours * 3600) * S
    config = ReplayConfig(ENV, 10 * S, end - 10 * S, every * S, LatencyModel(10 * MS, 40 * MS, 30 * MS), TiePolicy.ADVERSE_FIRST, 1, {}, {}, "bench")
    rules, account = replace(RULES, close_ns=10 * end), LedgerAccount()
    venue = SimVenue(data_environment=ENV, rules=lambda *_: rules, grade=lambda *_: Grade.C)
    books = BookStore(root).manifest["books_sha256"]
    began = time.perf_counter()
    result, _ = replay_from_books(config, root, books, names(markets), end - S, [], {}, Minutely(), venue, account)
    seconds = time.perf_counter() - began
    if failed := result.stats.get("strategy_errors", 0):
        raise RuntimeError(f"策略出错 {failed} 次，量的不是正常负载")
    return {
        "events": result.manifest["event_count"], "decisions": len(config.decision_times()), "orders": len(account.ledger.intents()), "fills": len(account.ledger.postings()),
        "trace_rows": len(result.trace), "seconds": round(seconds, 1),
    }  # fmt: skip


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=24)
    for name, default in (("rate", 10), ("markets", 1), ("every", 1)):
        p.add_argument(f"--{name}", type=int, default=default)
    p.add_argument("--stage", choices=("build", "run"), help=argparse.SUPPRESS)
    p.add_argument("--root", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    size = a.hours, a.rate, a.markets, a.every
    if a.stage:
        row = {"build": build, "run": run}[a.stage](a.root, *size)
        unit = 1 if sys.platform == "darwin" else 1024
        print(json.dumps(row | {"peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 2**20)}))
        return 0
    with tempfile.TemporaryDirectory() as work:
        for stage in ("build", "run"):
            args = [sys.executable, __file__, "--stage", stage, "--root", f"{work}/books", *(x for k, v in zip(("hours", "rate", "markets", "every"), size, strict=True) for x in (f"--{k}", str(v)))]
            out = subprocess.run(args, capture_output=True, text=True, check=False)
            if out.returncode:
                print(out.stderr, file=sys.stderr)
                return 1
    print(json.dumps({"hours": a.hours, "rate": a.rate, "markets": a.markets, "every": a.every} | json.loads(out.stdout.splitlines()[-1]), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
