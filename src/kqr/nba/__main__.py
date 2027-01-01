"""NBA 跨场组合：先由留存生成某一时刻的全场快照，再评估组合。不下单，也没有下单能力。

    python -m kqr.nba build --data-dir <留存目录> --environment prod --at 2030-01-04T22:00:00Z --out slate.json
    python -m kqr.nba evaluate --slate slate.json --config <私有配置>.json --source market_mid --out report.json
    python -m kqr.nba evaluate --synthetic --out report.json

返回码：0 完成；1 输入不合法；2 参数错误；3 已写出，但没有一场可入样。
"""

import argparse
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from kqr.core.canonical import utc_ns
from kqr.nba import scenario
from kqr.nba.combine import ALLOCATORS, Config, check_cash, check_units, plan
from kqr.nba.forecasts import ForecastTable
from kqr.nba.report import chances, comparison, construction, replayed
from kqr.nba.slate import build, candidates, records
from kqr.nba.strategy import Execution
from kqr.nba.synthetic import APPROVED

CONFIG_KEYS = {"combine", "step_e2", "precision_e6", "cash_e6"}


def _unique(pairs: list[tuple[str, object]]) -> dict:
    """同一层写了两次的键，json 默认取后一个。配置里这样写即拒绝。"""
    if len(out := dict(pairs)) != len(pairs):
        raise ValueError("配置里有重复的键")
    return out


def _cash(raw: dict) -> dict[int, int]:
    """分片只收十进制的唯一写法，"03"、"+3"、" 3" 等都会与 "3" 混为一个分片，一律拒绝。"""
    if not isinstance(raw, dict) or any(not (k.isascii() and k.isdigit()) or k != str(int(k)) for k in raw):
        raise ValueError("cash_e6 的分片须写作十进制非负整数，不带空格、正负号或前导零")
    cash = {int(k): v for k, v in raw.items()}
    check_cash(cash)
    return cash


def _evaluate(slate: dict, config: dict, source: str) -> tuple[dict, bool]:
    """三种分配使用同一快照、同一概率来源与同一预算。"""
    if set(config) != CONFIG_KEYS:
        raise ValueError(f"配置须恰好给出 {', '.join(sorted(CONFIG_KEYS))}")
    check_units(config["step_e2"], config["precision_e6"])
    cash = _cash(config["cash_e6"])
    base, (found, excluded) = Config.load(config["combine"]), candidates(slate, source)
    exploratory = any(c.forecast.exploratory for c in found)
    if exploratory and base.budget_e6 is not None:
        raise ValueError("概率的首次可用时刻没有证据，只能做不带预算的归一化研究")
    if base.budget_e6 is not None and not cash:
        raise ValueError("给出预算时须给出各分片现金")
    made = {}
    for name in ALLOCATORS:
        p = plan(found, excluded, (), replace(base, allocator=name), cash_e6=cash, step_e2=config["step_e2"], precision_e6=config["precision_e6"])
        made[name] = {"chances": chances([p], replace(base, allocator=name)), **construction(found, p, depth=slate["depth"])}
    return {"slate_sha256": slate["sha256"], "source": source, "exploratory": exploratory, "at_ns": slate["at_ns"], "allocators": made, "net_return": None, "why_no_net_return": "没有完整深度与成交证据"}, bool(found)


def _synthetic() -> dict:
    data, reports = scenario.inputs(), []
    with tempfile.TemporaryDirectory() as tmp:
        for name in ALLOCATORS:
            run = scenario.run(data, replace(scenario.CONFIG, allocator=name), Path(tmp) / f"{name}.db")
            reports.append(replayed(run))
            run.account.close()
    return {"synthetic": True, "comparison": comparison(reports), "allocators": {r["allocator"]: r for r in reports}}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kqr.nba", description="NBA 赛前跨场组合模拟")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="由留存生成全场快照")
    b.add_argument("--data-dir", type=Path)
    b.add_argument("--synthetic", action="store_true", help="用内置合成场景代替留存")
    b.add_argument("--environment", choices=["prod", "synthetic"])
    b.add_argument("--at", help="决策时刻，RFC 3339")
    b.add_argument("--forecasts", type=Path, help="外部概率表 CSV")
    b.add_argument("--exploratory-forecasts", action="store_true", help="没有首次可用证据的概率行按所写时刻假定可用，结果只供探索")
    b.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("evaluate", help="三种分配并列评估")
    e.add_argument("--slate", type=Path)
    e.add_argument("--config", type=Path, help="私有配置，不得入库")
    e.add_argument("--source", choices=["market_mid", "rating", "external"], default="external")
    e.add_argument("--synthetic", action="store_true", help="跑内置三场场景，含成交与结算")
    e.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    real = (a.data_dir, a.environment, a.at) if a.command == "build" else (a.slate, a.config)
    if a.synthetic and any(real) or not a.synthetic and not all(real):
        p.error("须给出全部输入，或只用 --synthetic")
    if a.out.exists():
        p.error(f"{a.out} 已存在，不覆盖")
    try:
        if a.command == "build":
            table = ForecastTable(a.forecasts.read_text(encoding="utf-8"), exploratory=a.exploratory_forecasts) if a.forecasts else None
            x = Execution(step_e2=1, precision_e6=100)  # 快照只用其中的有效期与精度取费率
            if a.synthetic:
                out = build(scenario.pages().rows, "synthetic", scenario.START, execution=x, table=table or scenario.forecasts(), approvals=APPROVED, schedule=scenario.SCHEDULE)
            else:
                out = build(records(a.data_dir), a.environment, utc_ns(a.at), execution=x, table=table)
            usable = any(not g["reason"] for g in out["games"])
        elif a.synthetic:
            out, usable = _synthetic(), True
        else:
            out, usable = _evaluate(json.loads(a.slate.read_text(encoding="utf-8")), json.loads(a.config.read_text(encoding="utf-8"), object_pairs_hook=_unique), a.source)
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as err:
        print(f"输入不合法：{type(err).__name__}: {err}", file=sys.stderr)
        return 1
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if usable else 3


if __name__ == "__main__":
    sys.exit(main())
