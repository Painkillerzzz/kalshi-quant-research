"""多文件批次的齐套判定。

必需集合在采集之前定义。实际收到什么不能反过来决定需要什么，否则漏掉的文件不会被发现。
"""

from dataclasses import dataclass

from kqr.core.canonical import digest


@dataclass(frozen=True)
class RequiredSet:
    source: str
    model: str
    horizon: str
    names: tuple[str, ...]

    def __post_init__(self):
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("必需集合不能为空或重复")

    @property
    def required_set_id(self) -> str:
        return digest({"source": self.source, "model": self.model, "horizon": self.horizon, "names": sorted(self.names)})


@dataclass(frozen=True)
class Batch:
    run_id: str
    required_set_id: str
    visibility_tier: str
    complete_at_ns: int | None
    available_at_ns: int | None
    inputs: tuple[dict, ...]
    missing: tuple[str, ...]
    changed_later: tuple[dict, ...]  # 齐套后内容又变的文件，需人工判定修订，不自动混用

    @property
    def usable(self) -> bool:
        return self.available_at_ns is not None


def _intact(r: dict) -> bool:
    return r["size_bytes"] > 0 and r["declared_size_bytes"] == r["size_bytes"] and r["format_ok"]


def assess(required: RequiredSet, run_id: str, records) -> list[Batch]:
    """前向与回补分开判定，互不影响；结果与读入顺序无关。回补没有发布证据，恒为 V3。"""
    mine = [r for r in records if r["kind"] == "external_object" and r["run_id"] == run_id and r["required_set_id"] == required.required_set_id]
    out = []
    for mode, stamp in (("forward", "received_at_ns"), ("backfill", "backfilled_at_ns")):
        rows = sorted((r for r in mine if r["retrieval_mode"] == mode), key=lambda r: (r[stamp], r["recorder_instance_id"], r["ingest_seq"]))
        if not rows:
            continue
        first = {}
        for r in rows:
            if _intact(r) and r["name"] in required.names:
                first.setdefault(r["name"], r)
        missing = tuple(n for n in required.names if n not in first)
        changed = tuple(r for r in rows if _intact(r) and r["name"] in first and r["blob_sha256"] != first[r["name"]]["blob_sha256"])
        complete = available = None
        if mode == "forward" and not missing:
            complete = max(r["received_at_ns"] for r in first.values())
            available = max(complete, *(r["processed_at_ns"] for r in first.values()))
        inputs = tuple(first[n] for n in required.names if n in first)
        out.append(Batch(run_id, required.required_set_id, "V1" if mode == "forward" else "V3", complete, available, inputs, missing, changed))
    return out
