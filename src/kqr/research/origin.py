"""核实盘口库确由登记的原始段构建而来，正式评估在运行之前做一次（G2-125-02）。

库里的 evidence_sha256 是构建时写进去的，直接调用构建函数可以随意声明，两处写着同一个值也证明不了什么。
所以这里三样东西各自独立取得：登记的摘要取自评估口径，质量报告按自带摘要核对，原始段逐个读回重算；
再由原始段按当前代码重建一份，与所给的库逐文件比较。不同输入而声明相同的库因此会被发现。

能力边界：证明的是库与这份原始段一致，不能证明原始段本身没有被伪造；那由录制端的段摘要与清单负责。
"""

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from kqr.book.build import write_books
from kqr.book.store import BookStore
from kqr.core.canonical import digest
from kqr.ingest.evidence import verify_evidence
from kqr.replay.provenance import Unverified

CONTENT = ("schema_version", "environment", "records_through_ns", "segments", "evidence_sha256", "damaged", "builder_sha256", "rows", "files", "markets", "lanes")


@dataclass(frozen=True)
class Origin:
    """三样东西的位置。都须是冻结的副本：录制仍在写入的目录，摘要会一直变。"""

    data_dir: Path  # 原始段
    report: Path  # 同一批原始段的质量报告，kqr.build 的输出
    books: Path  # 盘口库
    scratch: Path | None = None  # 重建所用的临时目录，须容得下一份盘口库。不给则用系统默认

    def verified(self, *, books_sha256: str, evidence_sha256: str, quality_sha256: str) -> BookStore:
        """三个摘要取自登记。核实后返回打开的库，不符即抛出 Unverified。耗时与重建一次相当。"""
        report = json.loads(Path(self.report).read_text(encoding="utf-8"))
        stated = {k: v for k, v in report.items() if k != "build_sha256"}
        if not digest(stated) == report.get("build_sha256") == quality_sha256:
            raise Unverified("质量报告与其摘要或登记的不符")
        evidence = verify_evidence(Path(self.data_dir))
        if not digest(evidence.files) == report.get("evidence_sha256") == evidence_sha256:
            raise Unverified("原始段、质量报告与登记的输入证据不是同一份")
        store = BookStore(self.books)
        if store.manifest["books_sha256"] != books_sha256:
            raise Unverified("盘口库不是登记的那一份")
        damaged = [d for d in evidence.reader.damaged_spans() if f"damaged/{d['name']}" in evidence.files]
        with tempfile.TemporaryDirectory(prefix="kqr-origin-", dir=self.scratch) as tmp:
            again = write_books(evidence.reader.records, Path(tmp) / "books", damaged, {"segments": evidence.reader.segments, "evidence_sha256": evidence_sha256})
        if again["pyarrow"] != store.manifest["pyarrow"]:
            raise Unverified("盘口库由另一版本的 pyarrow 写出，无法逐文件比较，须用当前环境重建")
        if wrong := [k for k in CONTENT if again[k] != store.manifest.get(k)]:
            raise Unverified(f"盘口库与由原始段重建的结果不同: {', '.join(wrong)}")
        return store
