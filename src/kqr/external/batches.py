"""多文件批次的清单与齐套判定。

清单在取数之前写入段文件，绑定环境、来源、模型、批次，以及每个输入的路径、字节范围与格式。
实际收到什么不能反过来决定需要什么，也不能只凭名称认定某个对象就是所需输入。
"""

import re
from dataclasses import dataclass
from functools import cached_property

from kqr.core.canonical import digest

FORMATS = ("grib2", "opaque")


@dataclass(frozen=True)
class Input:
    name: str
    path: str
    format: str = "opaque"
    byte_range: tuple[int, int] | None = None  # 闭区间

    def __post_init__(self):
        if not self.name or self.format not in FORMATS:
            raise ValueError("输入缺名称或格式未知")
        if not re.fullmatch(r"(/[A-Za-z0-9_.=-]+)+", self.path) or "/." in self.path:
            raise ValueError("对象路径不合法")
        if self.byte_range and not 0 <= self.byte_range[0] <= self.byte_range[1]:
            raise ValueError("字节范围不合法")
        if self.byte_range:
            object.__setattr__(self, "byte_range", tuple(self.byte_range))

    def as_dict(self) -> dict:
        return {"name": self.name, "path": self.path, "format": self.format, "byte_range": list(self.byte_range) if self.byte_range else None}


@dataclass(frozen=True)
class BatchPlan:
    environment: str
    source: str
    model: str
    horizon: str
    run_id: str
    inputs: tuple[Input, ...]

    def __post_init__(self):
        object.__setattr__(self, "inputs", tuple(self.inputs))  # 摘要只算一次，其后不得再变
        if not self.inputs or not all((self.environment, self.source, self.model, self.horizon, self.run_id)):
            raise ValueError("清单不完整")
        if len({i.name for i in self.inputs}) != len(self.inputs) or len({(i.path, i.byte_range) for i in self.inputs}) != len(self.inputs):
            raise ValueError("输入名称与对象位置都必须互不相同")

    def as_dict(self) -> dict:
        return {"environment": self.environment, "source": self.source, "model": self.model, "horizon": self.horizon, "run_id": self.run_id,
                "inputs": [i.as_dict() for i in sorted(self.inputs, key=lambda i: i.name)]}  # fmt: skip

    @property
    def batch(self) -> tuple:
        return (self.environment, self.source, self.model, self.horizon, self.run_id)

    @cached_property
    def plan_id(self) -> str:
        """清单不可变，逐条核对对象时反复用到，只算一次。"""
        return digest(self.as_dict())


def plan_from_dict(d: dict) -> BatchPlan:
    inputs = tuple(Input(i["name"], i["path"], i["format"], tuple(i["byte_range"]) if i["byte_range"] else None) for i in d["inputs"])
    return BatchPlan(d["environment"], d["source"], d["model"], d["horizon"], d["run_id"], inputs)


def plan_from_record(rec: dict) -> BatchPlan:
    """由段文件重建清单，并核对其摘要与所在环境。"""
    plan = plan_from_dict(rec["plan"])
    if plan.plan_id != rec["plan_id"] or plan.environment != rec["environment"]:
        raise ValueError("清单与其摘要或环境不符")
    return plan


@dataclass(frozen=True)
class Batch:
    plan: BatchPlan
    visibility_tier: str
    complete_at_ns: int | None
    available_at_ns: int | None
    inputs: tuple[dict, ...]
    missing: tuple[str, ...]
    blocked: str | None  # 齐套之前对象被替换，或无法证明同一对象的各分段属于同一版本
    changed_later: tuple[dict, ...]  # 齐套后的变化，只提示，不回写原结论
    rejected: tuple[tuple[str, dict], ...]  # (原因, 记录)

    @property
    def usable(self) -> bool:
        return self.available_at_ns is not None


def intact(r: dict) -> bool:
    if r["size_bytes"] <= 0 or r["declared_size_bytes"] != r["size_bytes"] or not r["format_ok"]:
        return False
    if r["byte_range"] is None:
        return True
    start, end = r["byte_range"]
    return r["served_range"] == r["byte_range"] and r["size_bytes"] == end - start + 1 and r["object_size_bytes"] is not None and r["object_size_bytes"] > end


def _mismatch(plan: BatchPlan, planned_seq: int, r: dict) -> str | None:
    want = next((i.as_dict() for i in plan.inputs if i.name == r["name"]), None)
    if r["plan_id"] != plan.plan_id:
        return "other_plan"
    if r["environment"] != plan.environment:
        return "wrong_environment"
    if r["source"] != plan.source:
        return "wrong_source"
    if want is None or (r["path"], r["byte_range"], r["format"]) != (want["path"], want["byte_range"], want["format"]):
        return "wrong_object"
    if r["ingest_seq"] <= planned_seq:
        return "before_plan"
    return None


def _changed(rows: list[dict]) -> bool:
    """同一输入的内容，或同一路径的对象标识，是否变过。

    对象标识按路径比较，因为一个对象可以拆成多个范围；不同路径互不要求一致。
    残缺读取也带有对象标识，可以证明替换发生过。
    """
    for name in {r["name"] for r in rows}:
        if len({r["blob_sha256"] for r in rows if r["name"] == name and intact(r)}) > 1:
            return True
    for path in {r["path"] for r in rows}:
        same = [r for r in rows if r["path"] == path]
        if any(len({r[k] for r in same if r[k] is not None}) > 1 for k in ("object_version", "etag", "last_modified_ns")):
            return True
        if len({r["object_size_bytes"] for r in same if intact(r)}) > 1:
            return True
    return False


def _real_version(v: str | None) -> bool:
    """S3 在未启用或暂停版本控制时返回字面值 null，同键的 null 版本可以被覆盖，不能作证。"""
    return v is not None and re.fullmatch(r"[\x21-\x7e]+", v) is not None and v.lower() != "null"


def _strong_etag(v: str | None) -> bool:
    """RFC 9110 的强实体标签：带双引号、不含空白与引号。空标签虽合法但不携带信息，一并排除。"""
    return v is not None and re.fullmatch(r'"[\x21\x23-\x7e\x80-\xff]+"', v) is not None


def _unproven(rows: list[dict]) -> bool:
    """同一对象的多个分段必须共有真实版本号或合法强 ETag。Last-Modified 精度只到秒，不能作证。"""
    for path in {r["path"] for r in rows}:
        same = [r for r in rows if r["path"] == path]
        if len(same) > 1 and not any(
            len({r[k] for r in same}) == 1 and genuine(same[0][k]) for k, genuine in (("object_version", _real_version), ("etag", _strong_etag))
        ):
            return True
    return False


def assess(records, batch: tuple) -> list[Batch]:
    """对一个批次按前向、回补分别判定。结果与读入顺序无关。

    同一批次以最早写入的清单为准，后来的不同清单不改变结论。回补没有发布证据，恒为 V3。
    """
    records = sorted(records, key=lambda r: r["ingest_seq"])
    plans = [(r["ingest_seq"], plan_from_record(r)) for r in records if r["kind"] == "batch_plan"]
    planned_seq, plan = next(((s, p) for s, p in plans if p.batch == batch), (None, None))
    if plan is None:
        return []  # 没有清单就没有齐套可言
    siblings = {p.plan_id for _, p in plans if p.batch == batch}  # 按其他清单取得的观测列为拒绝，不静默丢弃
    mine = [r for r in records if r["kind"] == "external_object" and r["plan_id"] in siblings]
    names = [i.name for i in plan.inputs]
    out = []
    for mode in ("forward", "backfill"):
        rows, rejected, first = [], [], {}
        completed_at = None  # 齐套时的序号
        for r in (r for r in mine if r["retrieval_mode"] == mode):
            if why := _mismatch(plan, planned_seq, r):
                rejected.append((why, r))
                continue
            rows.append(r)
            if intact(r) and completed_at is None:
                first.setdefault(r["name"], r)
                if len(first) == len(names):
                    completed_at = r["ingest_seq"]
        if not rows and not rejected:
            continue
        before = [r for r in rows if completed_at is None or r["ingest_seq"] <= completed_at]
        blocked = "replaced_before_complete" if _changed(before) else None
        if not blocked and _unproven(list(first.values())):
            blocked = "segments_not_proven_same_object"
        later = tuple(r for r in rows if completed_at is not None and r["ingest_seq"] > completed_at and _changed([first[r["name"]], r]))
        complete = available = None
        if mode == "forward" and completed_at is not None and not blocked:
            complete = max(r["received_at_ns"] for r in first.values())
            available = max(complete, *(r["processed_at_ns"] for r in first.values()))
        out.append(Batch(
            plan, "V1" if mode == "forward" else "V3", complete, available,
            tuple(first[n] for n in names if n in first), tuple(n for n in names if n not in first),
            blocked, later, tuple(rejected),
        ))  # fmt: skip
    return out
