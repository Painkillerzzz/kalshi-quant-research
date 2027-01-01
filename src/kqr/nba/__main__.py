"""NBA 跨场组合：先由留存生成某一时刻的全场快照，再评估组合。不下单，也没有下单能力。

    python -m kqr.nba build --data-dir <留存目录> --environment prod --at 2030-01-04T22:00:00Z --licenses <许可登记>.json --out slate.json
    python -m kqr.nba evaluate --slate slate.json --config <私有配置>.json --licenses <许可登记>.json --source market_mid --out report.json
    python -m kqr.nba evaluate --synthetic --out report.json
    python -m kqr.nba dataset --task slate --data-dir <留存目录> --environment prod --first 2030-01-04 --last 2030-01-05 --commit <提交> --licenses <许可登记>.json --out <目录>
    python -m kqr.nba labels --dataset <数据集目录> --data-dir <留存目录> [--data-dir <盘口录制目录>] --licenses <许可登记>.json --out <标签目录>

返回码：0 完成；1 输入不合法；2 参数错误；3 已写出，但没有一场可入样，或没有一个可用结果。
"""

import argparse
import json
import logging
import os
import sys
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from functools import partial
from pathlib import Path
from uuid import uuid4

from kqr.core.canonical import utc_ns
from kqr.core.durable import sync
from kqr.nba import dataset, scenario
from kqr.nba.combine import ALLOCATORS, Config, check_cash, check_units, plan
from kqr.nba.fixtures import NbaCatalog
from kqr.nba.forecasts import ForecastTable
from kqr.nba.report import chances, comparison, construction, replayed
from kqr.nba.rules import APPROVALS
from kqr.nba.slate import build, candidates, external_rows, records, uses_table
from kqr.nba.strategy import Execution
from kqr.nba.synthetic import APPROVED

log = logging.getLogger(__name__)

FORECAST = "forecast"  # 许可登记里外部概率表的来源名称
TOP_ONLY = Execution(step_e2=1, precision_e6=100)  # 快照只用其中的有效期与精度取费率
CONFIG_KEYS = {"combine", "step_e2", "precision_e6", "cash_e6"}


def _unique(pairs: list[tuple[str, object]]) -> dict:
    """同一层写了两次的键，json 默认取后一个。配置与许可登记里这样写即拒绝。"""
    if len(out := dict(pairs)) != len(pairs):
        raise ValueError("有重复的键")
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
    if base.budget_e6 is not None and not cash:
        raise ValueError("给出预算时须给出各分片现金")
    made, exploratory = {}, False
    for name in ALLOCATORS:
        p = plan(found, excluded, (), replace(base, allocator=name), at_ns=slate["at_ns"], cash_e6=cash, step_e2=config["step_e2"], precision_e6=config["precision_e6"])
        exploratory = p.exploratory
        made[name] = {"chances": chances([p], replace(base, allocator=name)), **construction(found, p, depth=slate["depth"])}
    return {"slate_sha256": slate["sha256"], "source": source, "exploratory": exploratory, "at_ns": slate["at_ns"], "external_rows": external_rows(slate) if source == "external" else None, "allocators": made, "net_return": None, "why_no_net_return": "没有完整深度与成交证据"}, bool(found)


def _synthetic() -> dict:
    data, reports = scenario.inputs(), []
    with tempfile.TemporaryDirectory() as tmp:
        for name in ALLOCATORS:
            run = scenario.run(data, replace(scenario.CONFIG, allocator=name), Path(tmp) / f"{name}.db")
            reports.append(replayed(run))
            run.account.close()
    return {"synthetic": True, "comparison": comparison(reports), "allocators": {r["allocator"]: r for r in reports}}


def _registered(path: Path | None) -> dict:
    """每次都重新读登记，看得到其间的撤回。"""
    from kqr.data.manifest import read_registry

    if path is None:
        raise PermissionError("没有给出许可登记")
    return read_registry(path)


def _permit(path: Path | None, kinds: tuple[str, ...]) -> dict:
    """读入与写出都按同两项核对：派生内容既由本地使用得来，又要留存。kinds 为空即内置场景，不核对。"""
    if not kinds:
        return {}
    licenses = _registered(path)
    dataset.permit(licenses, "local_use", "store", kinds=kinds)
    return licenses


@contextmanager
def _staged(out: Path, check: Callable[[], object]):
    """先写到同一目录下的暂存路径，写完、落盘之后再核一次许可，随即改名到位。并发的撤回以这一次读取为准：此前撤回的不发布。

    不论因何失败都逐项删除暂存，一处删不掉不妨碍其余，残留写进日志与首因的附注，报出的仍是首因。"""
    tmp = out.with_name(f".{out.name}.{uuid4().hex}.tmp")
    try:
        yield tmp
        check()
        if tmp.is_dir():
            from kqr.data.store import publish

            publish(tmp, out)
        else:
            os.link(tmp, out)  # 目标已存在即失败，不像改名那样覆盖
    except BaseException as e:
        if tmp.is_dir():
            from kqr.data.store import discard  # 目录都由它的写入方写成，pyarrow 必已装好

            discard(tmp, e)
        elif note := _unlinked(tmp):
            e.add_note(note)
        raise
    _unlinked(tmp)  # 已经到位，多出的一个名字删不掉只报告，不算失败


def _unlinked(tmp: Path) -> str | None:
    """删除单个暂存文件，删不掉时记入日志并返回说明，不报错，免得盖住首因。"""
    try:
        tmp.unlink(missing_ok=True)
        return None
    except OSError as e:
        note = f"暂存没有删净，须人工删除 {tmp}: {e}"
        log.error(note)
        return note


def _save(tmp: Path, body: dict) -> None:
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(body, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
        f.flush()
        sync(f.fileno())


def _dataset(a) -> tuple[dict, bool]:
    from kqr.data.manifest import USES, License  # 读写数据集另需 pyarrow，其余命令不需要
    from kqr.data.store import write
    from kqr.data.view import build as slices

    allow = partial(_permit, a.licenses, () if a.synthetic else dataset.KINDS)
    licenses = allow()  # 先于打开留存
    if a.synthetic:
        rows, env, approvals, first, last = scenario.pages().rows, "synthetic", APPROVED, date(2030, 1, 4), date(2030, 1, 4)
        licenses = {k: License(**dict.fromkeys(USES, "allowed"), basis="合成数据") for k in dataset.KINDS}
    else:
        rows, env, approvals, first, last = records(a.data_dir), a.environment, APPROVALS, date.fromisoformat(a.first), date.fromisoformat(a.last)
    rows = dataset.relevant(rows)
    catalog = NbaCatalog(rows, env, approvals)
    listed = dataset.universe(catalog, a.task, first, last)
    m = dataset.manifest(rows, catalog, listed, a.task, commit=a.commit or "synthetic", licenses=licenses)
    extractor = dataset.EXTRACTORS[a.task]()
    allow()
    with _staged(a.out, allow) as tmp:
        made = write(tmp, m, extractor.features, listed, slices(listed, partial(_opened, extractor, catalog), m.snapshot_id), partition_ns=dataset.PARTITION_NS, licenses=None if a.synthetic else partial(_registered, a.licenses))
    return made, bool(made["slices"])


def _labels(a) -> tuple[dict, bool]:
    """数据集与标签分开写、分开授权。这里只读数据集的样本全集，不读特征，所以核对全集的来源与标签的来源，不要求特征独有的。成功即至少一个入样样本可正式评分；只有单侧或只有回补的照写，返回 3。"""
    from kqr.data.store import Dataset
    from kqr.data.vault import Vault, write_labels
    from kqr.ingest.segments import SegmentReader
    from kqr.nba.labels import KINDS, labels, relevant, summary

    now, sources = None if a.synthetic else partial(_registered, a.licenses), {*dataset.ROSTER, *KINDS}
    _permit(a.licenses, () if a.synthetic else tuple(sources))  # 先于读全集与打开留存
    d = Dataset(a.dataset, licenses=now)
    sources |= {*d.manifest["manifest"]["universe_sources"]}  # 清单另有声明的一并核对
    allow = partial(_permit, a.licenses, () if a.synthetic else tuple(sources))
    allow()
    rows = scenario.settled_pages().rows if a.synthetic else (r for root in a.data_dir for r in SegmentReader(root).records())
    universe = tuple(d.universe())
    made, states = labels(relevant(rows), d.manifest["manifest"]["environment"], universe)
    with _staged(a.out, allow) as tmp:
        wrote = write_labels(tmp, made, sources=sources, licenses=now)
        report = summary(made, states, universe, Vault(tmp, universe, licenses=now).scorer(2**63 - 1))  # 由写出的文件数出，与评分一方读到的相同
    return {**wrote, **report}, report["samples"]["scorable"] > 0


def _build(a) -> tuple[dict, tuple[str, ...]]:
    """(快照, 须核对许可的来源)。调用方给出的概率表不论页是否内置都须核对。"""
    kinds = (() if a.synthetic else dataset.KINDS) + ((FORECAST,) if a.forecasts else ())
    _permit(a.licenses, kinds)  # 先于打开概率表与留存
    table = ForecastTable(a.forecasts.read_text(encoding="utf-8"), exploratory=a.exploratory_forecasts) if a.forecasts else None
    if a.synthetic:
        return _builtin(table or scenario.forecasts()), kinds
    return build(records(a.data_dir), a.environment, utc_ns(a.at), execution=TOP_ONLY, table=table), kinds


def _builtin(table: ForecastTable) -> dict:
    return build(scenario.pages().rows, "synthetic", scenario.START, execution=TOP_ONLY, table=table, approvals=APPROVED, schedule=scenario.SCHEDULE)


def _judge(a) -> tuple[dict, bool, tuple[str, ...]]:
    """评估一份快照，报告同样是派生内容。只有与内置场景重新算出的逐项相同的快照才不核对许可，文件里自称合成不算。"""
    slate = json.loads(a.slate.read_text(encoding="utf-8"))
    kinds = () if slate == _builtin(scenario.forecasts()) else dataset.KINDS + ((FORECAST,) if uses_table(slate) else ())
    _permit(a.licenses, kinds)
    return *_evaluate(slate, json.loads(a.config.read_text(encoding="utf-8"), object_pairs_hook=_unique), a.source), kinds


def _opened(extractor, catalog):
    return extractor, dataset.sources(catalog)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kqr.nba", description="NBA 赛前跨场组合模拟")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="由留存生成全场快照")
    b.add_argument("--data-dir", type=Path)
    b.add_argument("--synthetic", action="store_true", help="用内置合成场景代替留存")
    b.add_argument("--environment", choices=["prod", "synthetic"])
    b.add_argument("--at", help="决策时刻，RFC 3339")
    b.add_argument("--licenses", type=Path, help="许可登记 JSON，同 dataset。用留存或给出概率表时必给，概率表的来源名为 forecast")
    b.add_argument("--forecasts", type=Path, help="外部概率表 CSV")
    b.add_argument("--exploratory-forecasts", action="store_true", help="没有首次可用证据的概率行按所写时刻假定可用，结果只供探索")
    b.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("evaluate", help="三种分配并列评估")
    e.add_argument("--slate", type=Path)
    e.add_argument("--config", type=Path, help="私有配置，不得入库")
    e.add_argument("--licenses", type=Path, help="许可登记 JSON，含快照所用的各来源。内置场景的快照不需要")
    e.add_argument("--source", choices=["market_mid", "rating", "external"], default="external")
    e.add_argument("--synthetic", action="store_true", help="跑内置三场场景，含成交与结算")
    e.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("dataset", help="由留存写出共享数据入口的数据集")
    d.add_argument("--task", choices=sorted(dataset.TASKS), required=True)
    d.add_argument("--data-dir", type=Path)
    d.add_argument("--synthetic", action="store_true", help="用内置合成场景代替留存")
    d.add_argument("--environment", choices=["prod", "synthetic"])
    d.add_argument("--first", help="首个比赛日，东部日期")
    d.add_argument("--last", help="末个比赛日，含当日")
    d.add_argument("--commit", help="生成代码的完整提交")
    d.add_argument("--licenses", type=Path, help="许可登记 JSON：来源到各用途状态与依据")
    d.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("labels", help="为一份数据集写出结算标签")
    t.add_argument("--dataset", type=Path, required=True)
    t.add_argument("--data-dir", type=Path, action="append", help="可给多个：轻量留存与盘口录制各有一部分")
    t.add_argument("--licenses", type=Path, help="许可登记 JSON，另须含 lifecycle，即盘口录制的生命周期帧")
    t.add_argument("--synthetic", action="store_true", help="用内置合成场景代替留存")
    t.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    real = {
        "build": lambda: (a.data_dir, a.environment, a.at), "evaluate": lambda: (a.slate, a.config),
        "dataset": lambda: (a.data_dir, a.environment, a.first, a.last, a.commit, a.licenses), "labels": lambda: (a.data_dir, a.licenses),
    }[a.command]()  # fmt: skip
    if a.synthetic and any(real) or not a.synthetic and not all(real):
        p.error("须给出全部输入，或只用 --synthetic")
    if a.out.exists():
        p.error(f"{a.out} 已存在，不覆盖")
    try:
        if a.command == "dataset":
            made, usable = _dataset(a)
            print(json.dumps({k: made[k] for k in ("snapshot_id", "samples", "slices", "content_sha256")}, indent=1))
            return 0 if usable else 3
        if a.command == "labels":
            made, usable = _labels(a)
            print(json.dumps(made, indent=1))
            return 0 if usable else 3
        kinds: tuple[str, ...] = ()
        if a.command == "build":
            out, kinds = _build(a)
            usable = any(not g["reason"] for g in out["games"])
        elif a.synthetic:
            out, usable = _synthetic(), True
        else:
            out, usable, kinds = _judge(a)
        with _staged(a.out, partial(_permit, a.licenses, kinds)) as tmp:
            _save(tmp, out)
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as err:
        print(f"输入不合法：{type(err).__name__}: {err}", file=sys.stderr)
        return 1
    return 0 if usable else 3


if __name__ == "__main__":
    sys.exit(main())
