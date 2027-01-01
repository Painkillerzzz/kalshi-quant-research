"""标准层的 Parquet 表：来源、日期、小时分区，不可变。相同的行得到相同的字节。"""

import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from kqr.core.durable import sync

SCHEMA_VERSION = "book-tables/4"
HOUR_NS = 3600 * 10**9
BATCH = 20_000
I, T = pa.int64(), pa.string()


def _schema(**columns) -> pa.Schema:
    """列名以下划线结尾的可为空。"""
    return pa.schema([pa.field(k.removesuffix("_"), v, nullable=k.endswith("_")) for k, v in columns.items()])


LEVEL = {"book_side": T, "yes_price_e4": I, "count_e2": I, "source_price_scale": T, "price_raw": T, "count_raw": T}
FRAME = {"lane": T, "market": T, "available_at_ns": I, "ingest_seq": I, "connection_instance_id": T, "sid": I, "source_seq": I, "clock_": I, "event_time_ns_": I, "raw_ref": T}
TRADE = {
    "trade_id": T, "market": T, "yes_price_e4": I, "count_e2": I, "taker_outcome_side": T, "is_block_trade": pa.bool_(), "trade_time_ms": I, "transport": T,
    "received_at_ns": I, "available_at_ns_": I, "visibility_tier": T, "withdrawn_at_ns_": I, "ingest_seq": I, "raw_ref": T,
}  # fmt: skip
SCHEMAS = {
    "book_snapshots": _schema(**FRAME, levels=pa.list_(pa.struct(list(_schema(**LEVEL))))),
    "book_deltas": _schema(**FRAME, **LEVEL),
    "book_states": _schema(lane=T, market=T, available_at_ns=I, ingest_seq=I, state=T, cause_=T, evidence_ref=T),
    "book_proofs": _schema(lane=T, available_at_ns=I, ingest_seq=I),
    "trade_proofs": _schema(lane=T, available_at_ns=I, ingest_seq=I, since_ms_=I, proved_ms_=I, cause_=T, evidence_ref=T),
    "depth_intervals": _schema(lane=T, market=T, start_ns=I, end_ns=I, state=T, cause_=T, evidence_ref=T),
    "certified_intervals": _schema(lane=T, market=T, start_ns=I, end_ns=I, state=T, cause_=T, evidence_ref=T),
    "trade_evidence": _schema(**TRADE),
    "trade_disputes": _schema(**TRADE),  # 同一编号有不同内容的全部证据，与 trade_evidence 重复存放，供跨市场判断争议
    "quarantine": _schema(raw_ref=T, reason=T, origin=T),
}  # fmt: skip


def partition(table: str, row: dict) -> str:
    """分区只取决于行本身。没有可见时刻的行各存一份。"""
    at = row.get("available_at_ns")
    if at is None or table == "trade_disputes":
        return f"{table}/source=kalshi/all"
    hours = at // HOUR_NS
    return f"{table}/source=kalshi/day={hours // 24:06d}/hour={hours % 24:02d}"


class TableWriter:
    """每张表同时只开一个小时分区：可见时刻递增，写过的分区不会再来。没有可见时刻的行另开一份，直到结束。"""

    def __init__(self, root: Path):
        self.root, self.files, self._open, self._rows = root, {}, {}, {}

    def add(self, table: str, row: dict) -> str:
        part = partition(table, row)
        key = table, part.endswith("/all")
        if key in self._open and self._open[key][0] != part:
            self._finish(key)
        if key not in self._open:
            path = self.root / part / "part-0.parquet"
            path.parent.mkdir(parents=True)  # 已存在即说明分区重复打开，报错
            self._open[key] = part, path, pq.ParquetWriter(path, SCHEMAS[table], compression="zstd")
            self._rows[key] = []
        rows = self._rows[key]
        rows.append(row)
        if len(rows) >= BATCH:
            self._flush(key)
        return part

    def _flush(self, key: tuple) -> None:
        if rows := self._rows[key]:
            self._open[key][2].write_table(pa.Table.from_pylist(rows, SCHEMAS[key[0]]))
            rows.clear()

    def _finish(self, key: tuple) -> None:
        self._flush(key)
        _, path, writer = self._open.pop(key)
        writer.close()
        path.chmod(0o400)
        with open(path, "rb") as f:
            sync(f.fileno())
            self.files[str(path.relative_to(self.root))] = hashlib.file_digest(f, "sha256").hexdigest()

    def close(self) -> dict[str, str]:
        for key in list(self._open):
            self._finish(key)
        return dict(sorted(self.files.items()))

    def abandon(self) -> None:
        for _, _, writer in self._open.values():
            writer.close()
