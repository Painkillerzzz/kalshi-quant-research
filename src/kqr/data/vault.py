"""标签的存取，实现 hindsight.LabelVault。目录与数据集分开，由持有标签的一方打开。"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from uuid import uuid4

from kqr.data.hindsight import LabelRow, TargetRow, history, known_by
from kqr.data.manifest import Registry, keeping, permission
from kqr.data.store import DatasetInvalid, _save, _sha, discard, publish, read_rows, verified, write_rows
from kqr.data.types import UniverseRow, text_sha256
from kqr.models.interface import Label


SCHEMA = "labels/1"
TABLES = ("labels", "targets")


def _grouped(rows: Iterable, key: Callable) -> dict:
    """每个市场或目标的全部行，逐组核对修订历史。"""
    out: dict = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return {k: history(v) for k, v in out.items()}


def _by_market(rows: Iterable[LabelRow]) -> dict[tuple[str, str], tuple[LabelRow, ...]]:
    return _grouped(rows, lambda r: (r.environment, r.ticker))


def _by_target(rows: Iterable[TargetRow]) -> dict[tuple, tuple[TargetRow, ...]]:
    return _grouped(rows, lambda r: (r.environment, r.entity, r.name))


def write_labels(root: Path, labels: Iterable[LabelRow], targets: Iterable[TargetRow] = (), *, sources: Iterable[str] = (), licenses: Registry | None = None) -> dict[str, int]:
    """两张表作为一批写出：先核对两表的修订历史，都写好后一次改名到位。任何一步失败都不留下内容，已存在的目录不覆盖。

    标签出自哪些来源由调用方写明，随表记下，读取时据此核对。有非合成的行时必须给出来源与现行许可登记，各来源须都准许本地使用与留存。
    """
    root, labels, targets, sources = Path(root), list(labels), list(targets), list(sources)
    environments = {r.environment for r in (*labels, *targets)}
    permit = keeping(environments, sources, licenses)
    if environments - {"synthetic"} and not sources:
        raise ValueError("非合成的标签须写明出自哪些来源")
    permit()
    if root.exists():
        raise FileExistsError(f"{root} 已存在，不覆盖")
    _by_market(labels), _by_target(targets)
    tmp = root.with_name(f".{root.name}.{uuid4().hex}.tmp")
    try:
        out = {"labels": write_rows(tmp / "labels.parquet", LabelRow, labels, lambda r: r.key), "targets": write_rows(tmp / "targets.parquet", TargetRow, targets, lambda r: r.key)}
        body = {"schema": SCHEMA, "environments": sorted(environments), "sources": sorted(set(sources)), "files": {t: _sha(tmp / f"{t}.parquet") for t in TABLES}}
        _save(tmp / "manifest.json", body | {"labels_sha256": text_sha256(body)})
        permit()
        publish(tmp, root)
    except BaseException as e:
        discard(tmp, e)
        raise
    return out


class Vault:
    """use 为本次读取标签的用途：训练传 training，评分传 local_use。打开时与每次询问都按现行登记核对标签的全部来源。

    licenses 与 Dataset 的同名参数相同，非合成数据必给；合成数据不给时不核对。
    """

    def __init__(self, root: Path, universe: Iterable[UniverseRow], *, use: str = "local_use", licenses: Registry | None = None):
        root = Path(root)
        try:
            body = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            stated = {k: v for k, v in body.items() if k != "labels_sha256"}
            if body["schema"] != SCHEMA or text_sha256(stated) != body["labels_sha256"]:
                raise DatasetInvalid("标签清单的版本或摘要不符")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise DatasetInvalid(f"标签缺失或不可读：{type(e).__name__}: {e}") from None
        self._permit = permission(body["environments"], body["sources"], (use,), licenses)
        self._permit()
        self._samples = {r.sample.sample_id: r for r in universe}
        labels, targets = (verified(root / f"{t}.parquet", body["files"][t]) for t in TABLES)
        self._labels, self._targets = _by_market(read_rows(labels, LabelRow)), _by_target(read_rows(targets, TargetRow))

    def known_at(self, sample_ids: Iterable[str], *, exploratory: bool = False) -> Mapping[str, int | None]:
        self._permit()
        out = {}
        for i in sample_ids:
            times = [min((t for r in rows if r.result is not None and (t := r.known_at_ns(exploratory=exploratory)) is not None), default=None) for rows in self._of(i).values()]
            out[i] = None if not times or None in times else max(times)
        return out

    def labels(self, sample_ids: Iterable[str], known_by_ns: int, *, exploratory: bool = False) -> Mapping[str, tuple[LabelRow, ...]]:
        self._permit()
        return {i: tuple(r for rows in self._of(i).values() if (r := known_by(rows, known_by_ns, exploratory=exploratory))) for i in sample_ids}

    def settlements(self, environment: str, tickers: Iterable[str], known_by_ns: int) -> Mapping[str, tuple[LabelRow, ...]]:
        """各市场截至 known_by_ns（含）有据可知的全部行，按先后排列，供样本外入口核对回放中的结算。没有时间证据的（V3）不列出。"""
        self._permit()
        found = {t: tuple(r for r in self._labels.get((environment, t), ()) if r.available_at_ns is not None and r.available_at_ns <= known_by_ns) for t in tickers}
        return {t: rows for t, rows in found.items() if rows}

    def targets(self, sample_ids: Iterable[str], name: str, known_by_ns: int, *, exploratory: bool = False) -> Mapping[str, TargetRow]:
        self._permit()
        out = {}
        for i in sample_ids:
            s = self._samples[i].sample
            if r := known_by(self._targets.get((s.environment, s.entity, name), ()), known_by_ns, exploratory=exploratory):
                out[i] = r
        return out

    def scorer(self, known_by_ns: int, *, exploratory: bool = False) -> Callable[[Iterable[str]], dict[str, tuple[Label, ...]]]:
        """供 kqr.research 取标签的函数。全部市场都有结果的样本才返回，其余视为尚未结算。"""

        def ask(sample_ids: Iterable[str]) -> dict[str, tuple[Label, ...]]:
            found = self.labels(sample_ids, known_by_ns, exploratory=exploratory)
            return {i: tuple(r.label() for r in rows) for i, rows in found.items() if rows and len(rows) == len(self._samples[i].tickers) and all(r.result is not None for r in rows)}

        return ask

    def _of(self, sample_id: str) -> dict[str, tuple[LabelRow, ...]]:
        r = self._samples[sample_id]
        return {t: self._labels.get((r.sample.environment, t), ()) for t in r.tickers}
