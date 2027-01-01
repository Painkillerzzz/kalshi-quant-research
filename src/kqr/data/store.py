"""数据集的写入与读取：样本全集、特征宽表、各序列分表，按 UTC 日分区的 Parquet。实现 types.DataAccess。

目录里没有标签，标签由 vault 另存。写完才改名到位，已存在的目录不覆盖；打开时核对清单与每个文件的摘要，读取每个分区时再核对一次，用的就是核对过的字节。
特征表的列：样本标识各列，每项特征一列取值（列名即特征名）与一列出处（列名加 #，为结构）。
存储自用的列以 # 开头，例如 #sample_id。特征与通道的名称不得含 #，所以不会与它们相冲。
序列表每个样本一行：#steps 为各步的时刻与出处，每个通道一列取值，长度为 步数 × 各轴长度之积，次序与 Step.values 相同；列名加 # 为缺失原因。
这是内部格式，读取一律经 Dataset：逐个取用 slices，按列成批取用 batches。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from contextlib import suppress
from functools import cached_property, partial
from itertools import chain, islice
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from kqr.core.canonical import ListDigest
from kqr.core.durable import sync
from kqr.data.codec import arrow_type, columns, decode, encode, row, table
from kqr.data.columnar import Batch, batch_of, rebatched
from kqr.data.manifest import USES, License, Manifest, Registry, keeping, registry
from kqr.data.types import Axis, FeatureSet, FeatureSpec, PredictionRow, Sample, Sequence, SequenceSpec, Slice, Stamp, Step, UniverseRow, Value, shard_of, text_sha256
from kqr.data.view import in_order
from kqr.models.interface import MarketTerms, PredictionRequest

SCHEMA = "dataset/2"
DAY_NS = 86_400 * 10**9
BATCH = 256
ARROW = {"fixed": pa.int64(), "float": pa.float64(), "category": pa.string(), "bool": pa.bool_()}
I, T = pa.int64(), pa.string()


log = logging.getLogger("kqr.data")


class DatasetInvalid(RuntimeError):
    pass


@dataclass(frozen=True)
class _Origin:
    reason: str | None
    stamp: Stamp | None
    valid_until_ns: int | None
    quality_flags: tuple[str, ...]


@dataclass(frozen=True)
class _StepOrigin:
    at_ns: int
    stamp: Stamp | None


@dataclass(frozen=True)
class _Head:
    sample: Sample
    group_id: str
    exploratory: bool
    terms: tuple[MarketTerms, ...]


def _feature_schema(features: FeatureSet) -> pa.Schema:
    out = [pa.field("#sample_id", T), pa.field("#decision_time_ns", I), *(f.with_name(f"#{f.name}") for f in columns(_Head))]
    for f in features.features:
        out += [pa.field(f.name, ARROW[f.dtype]), pa.field(f"{f.name}#", arrow_type(_Origin))]
    return pa.schema(out)


def _sequence_schema(spec: SequenceSpec) -> pa.Schema:
    out = [pa.field("#sample_id", T), pa.field("#decision_time_ns", I), pa.field("#reason", T), pa.field("#truncated", pa.bool_()), pa.field("#stamp", arrow_type(Stamp)), pa.field("#steps", pa.list_(arrow_type(_StepOrigin)))]
    for c in spec.channels:
        out += [pa.field(f"{c.name}", pa.list_(ARROW[c.dtype])), pa.field(f"{c.name}#", pa.list_(T))]
    return pa.schema(out)


def _feature_row(s: Slice) -> dict:
    out = {"#sample_id": s.sample.sample_id, "#decision_time_ns": s.sample.decision_time_ns, **{f"#{k}": v for k, v in row(_Head(s.sample, s.group_id, s.exploratory, s.terms)).items()}}
    for v in s.values:
        out |= {v.name: v.value, f"{v.name}#": row(_Origin(v.reason, v.stamp, v.valid_until_ns, v.quality_flags))}
    return out


def _sequence_row(s: Slice, q: Sequence, spec: SequenceSpec) -> dict:
    out = {"#sample_id": s.sample.sample_id, "#decision_time_ns": s.sample.decision_time_ns, "#reason": q.reason, "#truncated": q.truncated, "#stamp": encode(q.stamp, Stamp),
           "#steps": encode(tuple(_StepOrigin(x.at_ns, x.stamp) for x in q.steps), tuple[_StepOrigin, ...])}  # fmt: skip
    n = len(spec.channels)
    for i, c in enumerate(spec.channels):
        out |= {c.name: [v for x in q.steps for v in x.values[i::n]], f"{c.name}#": [r for x in q.steps for r in x.reasons[i::n]]}
    return out


def _sequence(spec: SequenceSpec, r: dict) -> Sequence:
    width, steps = math.prod(spec.shape[:-1]), []
    for k, x in enumerate(r["#steps"]):
        part = slice(k * width, (k + 1) * width)
        o = decode(x, _StepOrigin)
        cells = [[row for ch in zip(*(r[f"{c.name}{mark}"][part] for c in spec.channels), strict=True) for row in ch] for mark in ("", "#")]
        steps.append(Step(o.at_ns, tuple(cells[0]), tuple(cells[1]), o.stamp))
    return Sequence(spec.name, tuple(steps), r["#reason"], r["#truncated"], decode(r["#stamp"], Stamp))


def _value(f: FeatureSpec, r: dict) -> Value:
    o = decode(r[f"{f.name}#"], _Origin)
    return Value(f.name, r[f.name], o.reason, o.stamp, o.valid_until_ns, o.quality_flags)


def _folder(spec: SequenceSpec) -> str:
    """一个序列的目录。名称里的路径字符转义，不会落到别处。"""
    return f"sequences/{quote(spec.name, safe='').replace('.', '%2E')}"


# ---- 写入 ----


class _Parts:
    """一张表的逐分区写入。样本按决策时刻递增，所以同时只开一个分区。"""

    def __init__(self, root: Path, name: str, schema: pa.Schema, span_ns: int):
        self.root, self.name, self.schema, self.span = root, name, schema, span_ns
        self._at, self._file, self._writer, self._rows = None, None, None, []

    def add(self, r: dict) -> None:
        part = r["#decision_time_ns"] // self.span
        if part != self._at:
            self.close()
            path = self.root / self.name / f"from={part * self.span:020d}" / "part-0.parquet"
            path.parent.mkdir(parents=True)
            self._at, self._file = part, pa.OSFile(str(path), "wb")
            self._writer = pq.ParquetWriter(self._file, self.schema, compression="zstd")
        self._rows.append(r)
        if len(self._rows) == BATCH:
            self._flush()

    def _flush(self) -> None:
        if self._rows:
            self._writer.write_table(pa.Table.from_pylist(self._rows, self.schema))
            self._rows.clear()

    def close(self) -> None:
        if self._writer:
            self._flush()
            self._writer.close()
            self._file.close()
            self._file = self._writer = None

    def abandon(self) -> None:
        """放弃写出：没写下的行丢弃，先关文件再关写入器，因此连表尾也写不进去。关闭时的错误不再重要，文件随后删除。"""
        self._rows.clear()
        for x in (self._file, self._writer, self._writer):  # 写入器第一次关闭必因文件已关而失败，第二次才释放
            with suppress(Exception):
                x and x.close()
        self._file = self._writer = None


def discard(tmp: Path, cause: BaseException) -> None:
    """删除没有写成的暂存文件或目录，一处删不掉不妨碍其余。残留写进 cause 的附注与日志，cause 仍是首因。"""
    errors = []
    if tmp.is_dir():
        shutil.rmtree(tmp, onexc=lambda _, path, e: errors.append(f"{path}: {e}"))
    else:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as e:
            errors.append(f"{tmp}: {e}")
    if errors:
        note = f"暂存没有删净，须人工删除 {tmp}：{'；'.join(errors)}"
        cause.add_note(note)
        log.error(note)


def write(root: Path, manifest: Manifest, features: FeatureSet, universe: Iterable[UniverseRow], slices: Iterable[Slice], *, partition_ns: int = DAY_NS, licenses: Registry | None = None) -> dict:
    """写出一份数据集。切片须恰为全集中入选的样本，次序相同。返回清单。

    licenses 为取得现行许可登记的函数，非合成数据必给。条款、各列与样本全集所用的来源，以及清单列出而没有写明未采到的，须全部准许本地使用与留存；
    取切片之前、写的途中与改名到位之前各核对一次，任何一次不符都不留下内容。
    """
    root = Path(root)
    permit = keeping([manifest.environment], manifest.storing(features.sources), licenses)
    permit()
    if root.exists():
        raise FileExistsError(f"{root} 已存在，不覆盖")
    if manifest.feature_version != features.feature_version:
        raise ValueError("清单与特征的版本不符")
    rows, snapshot, tmp = in_order(universe), manifest.snapshot_id, root.with_name(f".{root.name}.{uuid4().hex}.tmp")
    if any(r.sample.environment != manifest.environment for r in rows):
        raise ValueError("样本与清单的环境不符")
    manifest.accounted(features.sources, {s for r in rows for s in r.expected_sources})
    main = _Parts(tmp, "features", _feature_schema(features), partition_ns)
    others = [_Parts(tmp, _folder(q), _sequence_schema(q), partition_ns) for q in features.sequences]
    content, wanted = ListDigest(), (r for r in rows if r.selected)
    try:
        (tmp / "universe").mkdir(parents=True)
        pq.write_table(table(UniverseRow, rows), tmp / "universe/part-0.parquet", compression="zstd")
        for s in slices:
            r = next(wanted, None)
            if r is None or (s.sample, s.group_id, s.snapshot_id) != (r.sample, r.group_id, snapshot):
                raise ValueError(f"切片 {s.sample.sample_id} 与全集的次序、分组或快照不符")
            features.check(s)
            main.add(_feature_row(s))
            for q, spec, p in zip(s.sequences, features.sequences, others, strict=True):
                p.add(_sequence_row(s, q, spec))
            content.add([s.sample.sample_id, s.content_sha256()])
            if content.count % BATCH == 0:
                permit()
        if missed := next(wanted, None):
            raise ValueError(f"入选的样本没有切片: {missed.sample}")
        for p in (main, *others):
            p.close()
        body = {
            "schema": SCHEMA, "snapshot_id": snapshot, "manifest": manifest_row(manifest), "features": asdict(features), "partition_ns": partition_ns, "storing_sources": sorted(manifest.storing(features.sources)),
            "samples": len(rows), "slices": content.count, "universe_sha256": text_sha256([asdict(r) for r in rows]), "content_sha256": content.hexdigest(),
            "files": {str(f.relative_to(tmp)): _sha(f) for f in sorted(tmp.rglob("*.parquet"))},
        }  # fmt: skip
        body = json.loads(json.dumps(body))
        _save(tmp / "manifest.json", body | {"dataset_sha256": text_sha256(body)})
        permit()
        publish(tmp, root)
    except BaseException as e:
        for p in (main, *others):
            p.abandon()
        discard(tmp, e)
        raise
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def publish(tmp: Path, root: Path) -> None:
    """把写好的目录一次改名到位。写的过程中别处已写成同一目录时报已存在。"""
    try:
        tmp.rename(root)
    except OSError:
        if root.is_dir():
            raise FileExistsError(f"{root} 已存在，不覆盖") from None
        raise


def manifest_row(m: Manifest) -> dict:
    """清单转为 JSON 内容。"""
    return {**{k: getattr(m, k) for k in m.__dataclass_fields__}, "sources": [asdict(s) for s in m.sources], "versions": dict(m.versions), "config": dict(m.config)}


def _sha(path: Path) -> str:
    with open(path, "rb") as f:
        sync(f.fileno())
        return hashlib.file_digest(f, "sha256").hexdigest()


def _save(path: Path, body: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.flush()
        sync(f.fileno())


# ---- 读取 ----


def _tuples(x):
    return tuple(_tuples(v) for v in x) if isinstance(x, list) else x


def _feature_set(d: dict) -> FeatureSet:
    spec = lambda r: FeatureSpec(**{k: _tuples(v) for k, v in r.items()})  # noqa: E731
    sequences = tuple(
        SequenceSpec(**(q | {"channels": tuple(map(spec, q["channels"])), "axes": tuple(Axis(a["name"], tuple(a["labels"])) for a in q["axes"])})) for q in d["sequences"]
    )
    return FeatureSet(d["name"], d["version"], tuple(map(spec, d["features"])), sequences)


class Dataset:
    """use 为本次读取的用途，每次读取都按它核对合约条款与所取各列的来源许可，不准许即报 PermissionError。

    licenses 为取得现行许可登记的函数，每次读取都重新调用，长时间的读取途中也会再核对；登记里没有的来源按未知处理。
    不给时用写入当时的登记，看不到其后的撤回，所以只限合成数据。
    """

    def __init__(self, root: Path, *, use: str = "local_use", licenses: Registry | None = None):
        if use not in USES:
            raise ValueError(f"没有这种用途: {use}")
        registry(licenses)
        self.root, self.use = Path(root), use
        try:
            self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
            stated = {k: v for k, v in self.manifest.items() if k != "dataset_sha256"}
            if self.manifest["schema"] != SCHEMA or text_sha256(stated) != self.manifest["dataset_sha256"]:
                raise DatasetInvalid("清单的版本或摘要不符")
            on_disk = {str(f.relative_to(self.root)) for f in self.root.rglob("*.parquet")}
            if on_disk != set(self.manifest["files"]) or any(_sha(self.root / f) != sha for f, sha in self.manifest["files"].items()):
                raise DatasetInvalid("文件与清单不符")
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise DatasetInvalid(f"数据集缺失或不可读：{type(e).__name__}: {e}") from None
        self.features, self.snapshot_id = _feature_set(self.manifest["features"]), self.manifest["snapshot_id"]
        stated = {s["name"]: License(**s["license"]) for s in self.manifest["manifest"]["sources"]}
        if licenses is None:
            if self.manifest["manifest"]["environment"] != "synthetic":
                raise ValueError("读取非合成数据须给出现行许可登记 licenses")
            licenses = partial(dict, stated)
        self._licenses = licenses

    @cached_property
    def _universe(self) -> dict[str, UniverseRow]:
        """样本全集，第一次用到时才解析，此前先核对许可。"""
        self._permit(())
        rows = pq.read_table(self._verified("universe")).to_pylist()
        return {r.sample.sample_id: r for r in (decode(x, UniverseRow) for x in rows)}

    def _verified(self, folder: str) -> pa.BufferReader:
        """一个文件的内容，摘要与清单不符即报错。返回的就是核对过的字节，此后文件再变也不影响。"""
        name = f"{folder}/part-0.parquet"
        return verified(self.root / name, self.manifest["files"].get(name))

    def _refused(self, names: Iterable[str]) -> tuple[list[str], dict[str, list[str]]]:
        """按此刻的登记，不准许本次用途的来源：合约条款与样本全集的，以及所列特征与序列各自的。"""
        now = self._licenses()
        bad = lambda sources: sorted({s for s in sources if not now.get(s, License()).allows(self.use)})  # noqa: E731
        sources = {f.name: f.source for f in self.features.features} | {q.name: [s for c in q.channels for s in c.source] for q in self.features.sequences}
        m = self.manifest["manifest"]
        return bad([*m["terms_sources"], *m["universe_sources"]]), {n: b for n in sorted(names) if (b := bad(sources[n]))}

    def _permit(self, names: Iterable[str]) -> None:
        common, refused = self._refused(names)
        if common:
            raise PermissionError(f"合约条款或样本全集的来源不准许用于 {self.use}: {common}")
        if refused:
            raise PermissionError(f"来源不准许用于 {self.use}: {refused}")

    def keeping(self) -> Callable[[], None]:
        """写出派生内容时的许可核对，来源与写出这份数据集时相同。"""
        return keeping([self.manifest["manifest"]["environment"]], self.manifest["storing_sources"], self._licenses)

    def allowed(self) -> frozenset[str]:
        """本次用途此刻可读的特征与序列名。切片都带合约条款，样本又由全集列出，二者的来源有一个不准许时一列也不可读。"""
        names = {x.name for x in (*self.features.features, *self.features.sequences)}
        common, refused = self._refused(names)
        return frozenset() if common else frozenset(names - refused.keys())

    def universe(self, *, start_ns=None, end_ns=None, entities=None) -> Iterator[UniverseRow]:
        self._permit(())  # 先核对再筛选，不准许时看不出有没有符合条件的
        for n, r in enumerate(self._listed(start_ns, end_ns, entities), 1):
            yield r
            if n % BATCH == 0:
                self._permit(())

    def _listed(self, start_ns, end_ns, entities) -> Iterator[UniverseRow]:
        wanted = None if entities is None else {tuple(e) for e in entities}
        for r in self._universe.values():
            t = r.sample.decision_time_ns
            if (start_ns is None or t >= start_ns) and (end_ns is None or t < end_ns) and (wanted is None or r.sample.entity in wanted):
                yield r

    def get(self, sample_id: str) -> Slice:
        self._permit(())
        r = self._universe[sample_id]
        if not r.selected:
            raise KeyError(f"样本已放弃: {r.excluded}")
        return next(self.slices(sample_ids=[sample_id]))

    def slices(self, *, start_ns=None, end_ns=None, entities=None, sample_ids=None, columns=None, shard=(0, 1)) -> Iterator[Slice]:
        names, parts = self._plan(start_ns, end_ns, entities, sample_ids, columns, shard)
        found = (s for part, wanted in parts for s in self._part(part, wanted, names))
        for n, s in enumerate(found, 1):
            yield s
            if n % BATCH == 0:
                self._permit(names)

    def batches(self, size: int, *, start_ns=None, end_ns=None, entities=None, sample_ids=None, columns=None, shard=(0, 1)) -> Iterator[Batch]:
        """与 slices 同样的样本、次序与许可核对，按列给出，每批恰为 size 个，末批除外。许可在每批之前与结束之前核对。"""
        if type(size) is not int or size < 1:
            raise ValueError("每批的样本数须为正整数")
        names, parts = self._plan(start_ns, end_ns, entities, sample_ids, columns, shard)
        features, sequences = self._chosen(names)
        for t in chain(rebatched((t for part, wanted in parts for t in self._tables(part, wanted, features, sequences)), size), [None]):
            self._permit(names)
            if t is not None:
                yield batch_of(t, features, sequences)

    def _plan(self, start_ns, end_ns, entities, sample_ids, columns, shard) -> tuple[set[str], list[tuple[str, set[str]]]]:
        """核对条件与许可，给出要读的列，以及各分区目录与其中要读的样本。"""
        index, count = shard
        if type(index) is not int or type(count) is not int or not 0 <= index < count:
            raise ValueError("分片序号须在 0 与份数之间")
        known = {x.name for x in (*self.features.features, *self.features.sequences)}
        names = known if columns is None else set(columns)
        if names - known:
            raise ValueError(f"没有这些列: {sorted(names - known)}")
        self._permit(names)
        asked = None if sample_ids is None else set(sample_ids)
        if asked is not None and asked - self._universe.keys():
            raise KeyError(f"没有这些样本: {sorted(asked - self._universe.keys())[:3]}")
        picked: dict[int, set[str]] = {}
        for r in self._listed(start_ns, end_ns, entities):
            i = r.sample.sample_id
            if r.selected and (asked is None or i in asked) and shard_of(i, count) == index:
                picked.setdefault(r.sample.decision_time_ns // self.manifest["partition_ns"], set()).add(i)
        return names, [(f"from={k * self.manifest['partition_ns']:020d}", picked[k]) for k in sorted(picked)]

    def _chosen(self, names: set[str]) -> tuple[list[FeatureSpec], list[SequenceSpec]]:
        return [f for f in self.features.features if f.name in names], [q for q in self.features.sequences if q.name in names]

    def _tables(self, where: str, wanted: set[str], features: list[FeatureSpec], sequences: list[SequenceSpec]) -> Iterator[pa.Table]:
        """一个分区按列的内容，每个序列收成一列。"""
        head = ["#sample_id", "#group_id", "#decision_time_ns", "#exploratory"]
        main = _batches(self._verified(f"features/{where}"), [*head, *(n for f in features for n in (f.name, f"{f.name}#"))], wanted)
        others = [_batches(self._verified(f"{_folder(q)}/{where}"), None, wanted) for q in sequences]
        for t, *qs in zip(main, *others, strict=True):
            if any(not q["#sample_id"].equals(t["#sample_id"]) for q in qs):
                raise DatasetInvalid("特征与序列的样本次序不同")
            if t.num_rows:
                out = pa.Table.from_batches([t])
                for spec, q in zip(sequences, qs, strict=True):
                    out = out.append_column(f"##{spec.name}", q.to_struct_array())
                yield out

    def _part(self, where: str, wanted: set[str], names: set[str]) -> Iterator[Slice]:
        features, sequences = self._chosen(names)
        head = ["sample", "group_id", "exploratory", "terms"]
        rows = _rows(self._verified(f"features/{where}"), ["#sample_id", *(f"#{k}" for k in head), *(n for f in features for n in (f.name, f"{f.name}#"))], wanted)
        others = [_rows(self._verified(f"{_folder(q)}/{where}"), None, wanted) for q in sequences]
        for r, *qs in zip(rows, *others, strict=True):
            if any(q["#sample_id"] != r["#sample_id"] for q in qs):
                raise DatasetInvalid("特征与序列的样本次序不同")
            h = _Head(**{k: decode(r[f"#{k}"], t) for k, t in zip(head, (Sample, str, bool, tuple[MarketTerms, ...]), strict=True)})
            yield Slice(h.sample, self.snapshot_id, self.features.feature_version, h.group_id, h.terms, tuple(_value(f, r) for f in features),
                        tuple(_sequence(q, x) for q, x in zip(sequences, qs, strict=True)), h.exploratory)  # fmt: skip


def _batches(file: pa.BufferReader, names: list[str] | None, wanted: set[str]) -> Iterator[pa.RecordBatch]:
    keys = pa.array(sorted(wanted), T)
    with pq.ParquetFile(file) as f:
        for batch in f.iter_batches(BATCH, columns=names):
            yield batch.filter(pc.is_in(batch["#sample_id"], value_set=keys))


def _rows(file: pa.BufferReader, names: list[str] | None, wanted: set[str]) -> Iterator[dict]:
    for batch in _batches(file, names, wanted):
        yield from batch.to_pylist()


# ---- 逐行的表：预测、标签、质量认证 ----


def write_rows(path: Path, cls, rows: Iterable, key, permit: Callable[[], None] = lambda: None) -> int:
    """写出一张表。主键相同且内容相同的只留一份，内容不同即报错。不覆盖已有文件。permit 在到位之前调用，报错即不留文件。"""
    seen: dict = {}
    for r in rows:
        if seen.setdefault(key(r), r) != r:
            raise ValueError(f"主键相同而内容不同: {key(r)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    ordered = iter(sorted(seen.values(), key=lambda r: text_sha256(list(key(r)))))
    try:
        with pq.ParquetWriter(tmp, pa.schema(columns(cls)), compression="zstd") as w:
            while part := list(islice(ordered, 4096)):
                w.write_table(table(cls, part))
        _sha(tmp)
        permit()
        os.link(tmp, path)  # 已存在即失败，不覆盖
    except BaseException as e:
        discard(tmp, e)
        raise
    tmp.unlink()
    return len(seen)


def write_predictions(path: Path, dataset: Dataset, made: Iterable[tuple[PredictionRow, PredictionRequest]]) -> int:
    """写出预测表。每行先对照数据集里的完整切片与样本全集核对归属，模型只读过一部分列也一样。一行不符则整份不写。

    预测由数据集派生，数据集的任一来源不准许本地使用与留存时同样不写。
    """
    permit = dataset.keeping()
    permit()
    made, asked = list(made), {}
    for p, q in made:
        asked.setdefault(p.sample_id, []).append((p, q))
    rows = {r.sample.sample_id: r for r in dataset.universe()}
    for s in dataset.slices(sample_ids=asked):
        for p, q in asked.pop(s.sample.sample_id):
            p.check(s, rows[s.sample.sample_id], q, dataset.features)
    if asked:
        raise ValueError(f"样本已放弃，不应有预测: {sorted(asked)[:3]}")
    return write_rows(path, PredictionRow, (p for p, _ in made), lambda r: r.key, permit)


def verified(path: Path, sha: str | None) -> pa.BufferReader:
    """文件内容，摘要不是 sha 即报错。返回的就是核对过的字节，此后文件再变也不影响。"""
    try:
        with pa.OSFile(str(path)) as f:  # 内存归 Arrow 所有。交给它 Python 的 bytes，工作线程在解释器关闭后释放时会卡住进程
            raw = f.read_buffer()
    except OSError as e:
        raise DatasetInvalid(f"文件与清单不符: {path.name}: {type(e).__name__}") from None
    if hashlib.sha256(raw).hexdigest() != sha:
        raise DatasetInvalid(f"文件与清单不符: {path}")
    return pa.BufferReader(raw)


def read_rows(path: Path | pa.BufferReader, cls) -> Iterator:
    with pq.ParquetFile(path) as f:
        for batch in f.iter_batches(4096):
            for r in batch.to_pylist():
                yield decode(r, cls)
