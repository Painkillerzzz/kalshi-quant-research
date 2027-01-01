"""KXBTC15M 的标签目录：写明属于哪份样本、依据哪一版条款，评分端据此核对来源。标签表的存取用 kqr.data.vault 的。

标签行只有结果与时间证据，看不出当时的规则映射是否已核准，所以另附 source.json。它防的是误用与混用，不是签名。
"""

import json
from collections.abc import Sequence
from pathlib import Path

from kqr.catalog.types import ContractQuery
from kqr.core.canonical import sha256
from kqr.data.hindsight import LabelRow
from kqr.data.store import Dataset, read_rows
from kqr.data.vault import Vault, write_labels
from kqr.samples.btc15m.slices import QUERIES, contract_at, mode

SCHEMA, TABLE, SOURCE = "btc15m-labels/1", "labels.parquet", "source.json"


def write_settled(root: Path, snapshot_id: str, rows: Sequence[LabelRow], contracts: ContractQuery, *, exploratory: bool = False) -> None:
    """写出标签目录，并在 source.json 记下它属于哪份样本、结果可知时依据哪一版条款及其映射状态，供 settled 核对。"""
    rules = []
    for r in rows:
        known = contract_at(contracts, r.environment, r.ticker, r.available_at_ns, exploratory=exploratory)
        if not known.ok:
            raise ValueError(f"{r.ticker} 没有可核对的合约定义: {known.reason}")
        rules.append({"ticker": r.ticker, "revision": r.revision, "definition_sha256": known.value.definition.definition_sha256, "definition_evidence": known.evidence_id, "mapping_status": known.value.mapping_status if exploratory else "mapped"})
    write_labels(root, rows)
    source = {"schema": SCHEMA, "snapshot_id": snapshot_id, "contracts": QUERIES[exploratory], "labels_sha256": _sha(root / TABLE), "rules": rules}
    (root / SOURCE).write_text(json.dumps(source, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def settled(root: Path, d: Dataset) -> Vault:
    """打开标签目录。须属于这份样本、与它用同一种合约查询；正式样本的每条标签都须依据已核准的映射。单独换掉标签目录或其中的表都不收。"""
    explored, _ = mode(d)
    try:
        source = json.loads((root / SOURCE).read_text(encoding="utf-8"))
        stated = [source[k] for k in ("schema", "snapshot_id", "contracts", "labels_sha256")]
        rules = {(r["ticker"], r["revision"]): r["mapping_status"] for r in source["rules"]}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"标签目录没有可用的来源说明: {type(e).__name__}") from None
    for given, want, what in zip(stated, (SCHEMA, d.snapshot_id, QUERIES[explored], _sha(root / TABLE)), ("版本", "所属样本", "合约查询方式", "内容摘要"), strict=True):
        if given != want:
            raise ValueError(f"标签目录的{what}与样本不符")
    if len(rules) != len(source["rules"]) or rules.keys() != {(r.ticker, r.revision) for r in read_rows(root / TABLE, LabelRow)}:
        raise ValueError("标签与所附的规则依据不是一一对应")
    if not explored and (bad := sorted(t for (t, _), status in rules.items() if status != "mapped")):
        raise ValueError(f"{len(bad)} 条标签依据的规则映射尚未核准，不能用于正式样本，例如 {bad[0]}")
    return Vault(root, d.universe())


def _sha(path: Path) -> str:
    return sha256(path.read_bytes())
