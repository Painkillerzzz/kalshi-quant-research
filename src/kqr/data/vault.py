"""标签的存取，实现 hindsight.LabelVault。目录与数据集分开，由持有标签的一方打开。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from kqr.data.hindsight import LabelRow, TargetRow, history, known_by
from kqr.data.store import read_rows, write_rows
from kqr.data.types import UniverseRow
from kqr.models.interface import Label


def write_labels(root: Path, labels: Iterable[LabelRow], targets: Iterable[TargetRow] = ()) -> dict[str, int]:
    return {
        "labels": write_rows(Path(root) / "labels.parquet", LabelRow, labels, lambda r: r.key),
        "targets": write_rows(Path(root) / "targets.parquet", TargetRow, targets, lambda r: r.key),
    }


class Vault:
    def __init__(self, root: Path, universe: Iterable[UniverseRow]):
        self._samples = {r.sample.sample_id: r for r in universe}
        self._labels: dict[tuple[str, str], list[LabelRow]] = {}
        self._targets: dict[tuple, list[TargetRow]] = {}
        for r in read_rows(Path(root) / "labels.parquet", LabelRow):
            self._labels.setdefault((r.environment, r.ticker), []).append(r)
        for r in read_rows(Path(root) / "targets.parquet", TargetRow):
            self._targets.setdefault((r.environment, r.entity, r.name), []).append(r)
        for table in (self._labels, self._targets):
            for k, rows in table.items():
                table[k] = history(rows)

    def known_at(self, sample_ids: Iterable[str], *, exploratory: bool = False) -> Mapping[str, int | None]:
        out = {}
        for i in sample_ids:
            times = [min((t for r in rows if r.result is not None and (t := r.known_at_ns(exploratory=exploratory)) is not None), default=None) for rows in self._of(i).values()]
            out[i] = None if not times or None in times else max(times)
        return out

    def labels(self, sample_ids: Iterable[str], known_by_ns: int, *, exploratory: bool = False) -> Mapping[str, tuple[LabelRow, ...]]:
        return {i: tuple(r for rows in self._of(i).values() if (r := known_by(rows, known_by_ns, exploratory=exploratory))) for i in sample_ids}

    def targets(self, sample_ids: Iterable[str], name: str, known_by_ns: int, *, exploratory: bool = False) -> Mapping[str, TargetRow]:
        out = {}
        for i in sample_ids:
            s = self._samples[i].sample
            if r := known_by(self._targets.get((s.environment, s.entity, name), []), known_by_ns, exploratory=exploratory):
                out[i] = r
        return out

    def scorer(self, known_by_ns: int, *, exploratory: bool = False) -> Callable[[Iterable[str]], dict[str, tuple[Label, ...]]]:
        """供 kqr.research 取标签的函数。全部市场都有结果的样本才返回，其余视为尚未结算。"""

        def ask(sample_ids: Iterable[str]) -> dict[str, tuple[Label, ...]]:
            found = self.labels(sample_ids, known_by_ns, exploratory=exploratory)
            return {i: tuple(r.label() for r in rows) for i, rows in found.items() if rows and len(rows) == len(self._samples[i].tickers) and all(r.result is not None for r in rows)}

        return ask

    def _of(self, sample_id: str) -> dict[str, list[LabelRow]]:
        r = self._samples[sample_id]
        return {t: self._labels.get((r.sample.environment, t), []) for t in r.tickers}
