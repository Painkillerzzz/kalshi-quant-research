"""执行记录的写出与重放。只凭记录里的配置与封存输入，重新执行并逐次核对摘要。"""

from __future__ import annotations

import json
import platform
from collections.abc import Iterable, Mapping, Sequence
from importlib import metadata
from itertools import zip_longest
from pathlib import Path

from kqr.core.canonical import sha256
from kqr.modules.graph import Plan, Registry, RunSpec, compile_graph, graph_from, read
from kqr.modules.run import CACHED, Outcome, Session, chained, code_version
from kqr.modules.types import KINDS, Envelope, _need, _plain

SCHEMA = "module-run/2"
NUMERIC = ("numpy", "scipy", "torch", "scikit-learn", "lightgbm", "xgboost", "pyarrow")  # 会影响数值结果的可选依赖，没有安装的记为空
FILES = ("graphs.json", "runs.jsonl", "nodes.jsonl")


def environment() -> dict[str, str | None]:
    """影响浮点结果、而代码摘要不含的运行条件。数学函数的末位取决于系统数学库，所以也记下它。"""
    found: dict[str, str | None] = {"python": f"{platform.python_implementation()} {platform.python_version()}", "system": platform.system(), "machine": platform.machine(), "libc": " ".join(platform.libc_ver()).strip() or platform.release()}
    for name in NUMERIC:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _line(row) -> str:
    return json.dumps(_plain(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def _rows(text: str) -> list[str]:
    """只按写出时的换行分行。splitlines 还会在 U+0085、U+2028 等处拆断，而这些字符可以原样出现在文字里。"""
    return text.split("\n")[:-1]


def _text(path: Path) -> str:
    """按原始字节解码。文本模式会把 CRLF 归一为 LF，只改换行的文件就看不出被动过。"""
    return path.read_bytes().decode()


def _replayable(plan: Plan, outcomes: Sequence[Outcome]) -> None:
    """重放从空状态与空缓存开始，依赖两者之外内容的结果无法单凭记录重现，不写成记录。"""
    _need(not any(row["shared_from"] == CACHED for o in outcomes for row in o.trace), "有结果来自跨运行的缓存，本记录格式不支持；须不带缓存重新执行")
    if any(n.spec.state_version for n in plan.nodes):
        seen: dict[str, tuple[int, str | None]] = {}
        for o in outcomes:
            count, previous = seen.get(o.run.run_id, (0, None))
            _need(o.order == count, "有状态的图须从头依次写出每一次执行，不得缺少，也不得从检查点开始")
            _need(o.previous == previous, "状态不是由记录里的前一次及更早的执行留下的，不同会话的执行不能拼在一起")
            seen[o.run.run_id] = count + 1, chained(previous, o)


def _texts(plan: Plan, outcomes: Sequence[Outcome]) -> dict[str, str]:
    return {
        "graphs.json": _line([g.to_dict() for g in plan.graphs()]),
        "runs.jsonl": "".join(_line({"outcome_sha256": o.sha256, "run": o.run}) for o in outcomes),
        "nodes.jsonl": "".join(_line({"run": i, **row, "envelope": o.envelopes[row["path"]]}) for i, o in enumerate(outcomes) for row in o.trace),
    }


def _manifest(plan: Plan, outcomes: Sequence[Outcome], texts: Mapping[str, str], where: Mapping[str, str | None]) -> str:
    return _line({"schema": SCHEMA, "plan_sha256": plan.sha256, "code_version": code_version(), "environment": where, "outcomes": len(outcomes), "modules": {n.path: n.spec for n in plan.nodes},
                  "files": {name: sha256(text) for name, text in texts.items()}})  # fmt: skip


def write(directory: Path, plan: Plan, outcomes: Sequence[Outcome]) -> None:
    """写入新目录；已存在则拒绝，不覆盖旧记录。"""
    _need(all(o.plan_sha256 == plan.sha256 for o in outcomes), "结果不是由这张图产生的")
    _replayable(plan, outcomes)
    texts = _texts(plan, outcomes)
    directory.mkdir(parents=True)
    for name, text in texts.items():
        (directory / name).write_bytes(text.encode())
    (directory / "manifest.json").write_bytes(_manifest(plan, outcomes, texts, environment()).encode())


def verify(directory: Path, leaves: Registry) -> list[Outcome]:
    """重新执行全部记录，由结果重新生成各文件与清单，任何一处不同即报错。leaves 为只含叶模块的注册表，复合模块从记录里读取。

    只适用于事后计算且输入全部封存的图；读可见状态或账户的图须经回放重跑，前向运行的实测时刻不可重现。

    同一份源码与同样锁定的依赖是逐字节相同的必要条件。运行环境与记录时不同仍会重跑：逐字节相同即一致，有任何差别即报不可比较，不设容差。
    """
    listed = _text(directory / "manifest.json")
    manifest = json.loads(listed)
    _need(manifest.get("schema") == SCHEMA, f"记录格式不是 {SCHEMA}")
    where, here = manifest["environment"], environment()
    changed = sorted(k for k in where.keys() | here.keys() if where.get(k) != here.get(k))
    note = f"；运行环境与记录时不同，两份结果不可比较: {[(k, where.get(k), here.get(k)) for k in changed]}" if changed else ""
    texts = {name: _text(directory / name) for name in FILES}
    _need({name: sha256(text) for name, text in texts.items()} == manifest["files"], "记录的文件被改动")
    _need(manifest["code_version"] == code_version(), "代码与记录时不同，不能逐字节重放")
    *inner, top = [graph_from(g) for g in json.loads(texts["graphs.json"])]
    for g in inner:
        leaves.add_graph(g)
    plan = compile_graph(top, leaves)
    _need(plan.sha256 == manifest["plan_sha256"], "按记录的配置编译出的图不同")
    _need(not any({"visible_state", "account_view"} & set(n.spec.capabilities) for n in plan.nodes), "读可见状态或账户的图须经回放重跑")
    rows = [json.loads(x) for x in _rows(texts["runs.jsonl"])]
    done = list(_again(plan, [_run(plan, r["run"]) for r in rows]))
    for i, (row, o) in enumerate(zip(rows, done, strict=True)):
        _need(o.sha256 == row["outcome_sha256"], f"第 {i} 次执行的结果与记录不同{note}")
    again = _texts(plan, done)
    for name in FILES:
        pairs = enumerate(zip_longest(_rows(texts[name]), _rows(again[name])), 1)
        _need(again[name] == texts[name], f"{name} 第 {next((i for i, (a, b) in pairs if a != b), '末')} 行与重新执行的结果不同{note}")
    _need(_manifest(plan, done, again, where) == listed, "清单与重新执行的结果不同")
    return done


def _again(plan: Plan, runs: Iterable[RunSpec]) -> Iterable[Outcome]:
    sessions: dict[str, Session] = {}
    for run in runs:
        _need(run.mode == "offline", "前向运行的实测时刻不可重现")
        if run.run_id not in sessions:
            sessions[run.run_id] = Session(plan, run.run_id)
        yield sessions[run.run_id].execute(run)


def _run(plan: Plan, row: dict) -> RunSpec:
    kinds = {i.name: KINDS[i.kind] for i in plan.spec.inputs}
    inputs = {k: read(Envelope, {**e, "payload": None, "status": "missing", "reason": "x"}, k) for k, e in row["inputs"].items()}
    for k, e in row["inputs"].items():
        fields = {f: getattr(inputs[k], f) for f in Envelope.__dataclass_fields__}
        inputs[k] = Envelope(**(fields | {"status": e["status"], "reason": e["reason"], "payload": None if e["payload"] is None else read(kinds[k], e["payload"], k)}))
    rest = read(RunSpec, {**row, "inputs": {}}, "运行")
    return RunSpec(**({f: getattr(rest, f) for f in RunSpec.__dataclass_fields__} | {"inputs": inputs}))
