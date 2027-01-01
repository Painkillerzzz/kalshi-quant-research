"""KXBTC15M 的标签目录：写明属于哪份样本、依据哪一版条款，评分端据此核对来源。标签表的存取用 kqr.data.vault 的。

标签行只有结果与时间证据，看不出当时的规则映射是否已核准，所以标签目录另附 source.json。核对所用的规则依据独立于标签目录：
样本旁的 rules.json 列出各合约条款与映射状态的历史，其摘要写进样本清单的输入，因此也决定样本的快照标识。
这些防的是误用与混用，不是签名。规则历史含决策之后的版本，只供评分端核对，不得作为特征，也不交给拟合方。
"""

import json
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from uuid import uuid4

from kqr.catalog.types import ContractQuery
from kqr.core.canonical import sha256
from kqr.data.hindsight import LabelRow
from kqr.data.store import Dataset, discard, publish, read_rows
from kqr.data.types import text_sha256
from kqr.data.vault import Vault, write_labels
from kqr.samples.btc15m.slices import QUERIES, contract_at, mode

SCHEMA, TABLE, SOURCE, RULES = "btc15m-labels/3", "labels.parquet", "source.json", "rules.json"
KEY = ("environment", "ticker", "revision", "observation")
BASIS = ("event_ticker", "definition_sha256", "definition_evidence", "mapping_status")
Rules = tuple[dict, ...]


def rule_history(contracts: ContractQuery, environment: str, changes: Mapping[str, Iterable[int]]) -> Rules:
    """各合约条款与映射状态随时间的历史，按合约与起始时刻排列。changes 为每份合约条款或状态可能改变的时刻。

    漏列改变的时刻不会放过错误：标签写出时按当时的查询记依据，与这里不符即拒绝。
    """
    out = []
    for ticker in sorted(changes):
        last = None
        for at in sorted(set(changes[ticker])):
            now = _basis(contracts, environment, ticker, at, exploratory=True)
            if now != last:
                out.append({"environment": environment, "ticker": ticker, "from_ns": at} | now)
                last = now
    return tuple(out)


def _basis(contracts: ContractQuery, environment: str, ticker: str, at_ns: int, *, exploratory: bool) -> dict:
    known = contract_at(contracts, environment, ticker, at_ns, exploratory=exploratory)
    if not known.ok:
        raise ValueError(f"{ticker} 没有可核对的合约定义: {known.reason}")
    status = known.value.mapping_status if exploratory else "mapped"
    return dict(zip(BASIS, (known.value.definition.event_ticker, known.value.definition.definition_sha256, known.evidence_id, status), strict=True))


def write_rules(path: Path, rules: Rules) -> None:
    path.write_text(json.dumps(rules, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _entry(r: LabelRow, basis: dict) -> dict:
    """一次观测所附的依据。标签所属的事件须与当时的合约定义相同，不能只凭合约代码认领结果。"""
    if r.event_ticker != basis["event_ticker"]:
        raise ValueError(f"{r.ticker} 的标签所属事件与合约定义不符")
    return {k: getattr(r, k) for k in KEY} | basis


def _known_at(r: LabelRow, exploratory: bool) -> int:
    if (at := r.known_at_ns(exploratory=exploratory)) is None:
        raise ValueError(f"{r.ticker} 的标签没有可知时刻的证据，不能用于正式样本")
    return at


def write_settled(root: Path, snapshot_id: str, rows: Sequence[LabelRow], contracts: ContractQuery, *, exploratory: bool = False) -> None:
    """写出标签目录，并在 source.json 记下它属于哪份样本，以及每次观测可知时依据哪一版条款及其映射状态，供 settled 核对。两者一批发布，中途失败不留内容，已有目录不覆盖。"""
    rules = [_entry(r, _basis(contracts, r.environment, r.ticker, _known_at(r, exploratory), exploratory=exploratory)) for r in rows]
    if root.exists():
        raise FileExistsError(f"{root} 已存在，不覆盖")
    tmp = root.with_name(f".{root.name}.{uuid4().hex}.tmp")
    try:
        write_labels(tmp, rows)
        source = {"schema": SCHEMA, "snapshot_id": snapshot_id, "contracts": QUERIES[exploratory], "labels_sha256": _sha(tmp / TABLE), "rules": rules}
        (tmp / SOURCE).write_text(json.dumps(source, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        publish(tmp, root)
    except BaseException as e:
        discard(tmp, e)
        raise


def settled(root: Path, d: Dataset) -> Vault:
    """打开 root/labels。须属于这份样本、与它用同一种合约查询，每次观测的规则依据须完整，并与样本所绑定的规则历史逐项相同，所属环境与事件也须一致；

    正式样本的每条标签都须依据已核准的映射。单独换掉标签目录、其中的表或其中的依据都不收。
    """
    explored, _ = mode(d)
    labels = root / "labels"
    source, history = _read(labels / SOURCE, "标签目录的来源说明"), _read(root / RULES, "样本的规则历史")
    if text_sha256(history) != dict(d.manifest["manifest"]["inputs"]).get("rules"):
        raise ValueError("规则历史与样本清单所记的不符")
    if not isinstance(source, dict) or source.keys() != {"schema", "snapshot_id", "contracts", "labels_sha256", "rules"} or not isinstance(source["rules"], list):
        raise ValueError("标签目录的来源说明缺项或多项")
    for name, want, what in (("schema", SCHEMA, "版本"), ("snapshot_id", d.snapshot_id, "所属样本"), ("contracts", QUERIES[explored], "合约查询方式"), ("labels_sha256", _sha(labels / TABLE), "内容摘要")):
        if source[name] != want:
            raise ValueError(f"标签目录的{what}与样本不符")
    versions: dict[tuple[str, str], list[dict]] = {}
    for v in history:
        versions.setdefault((v["environment"], v["ticker"]), []).append(v)
    want = []
    for r in read_rows(labels / TABLE, LabelRow):
        at, known = _known_at(r, explored), versions.get((r.environment, r.ticker), [])
        if not (n := bisect_right([v["from_ns"] for v in known], at)):
            raise ValueError(f"{r.ticker} 的标签可知时，规则历史里没有它在环境 {r.environment} 的条款")
        basis = {k: known[n - 1][k] for k in BASIS}
        if not explored and basis["mapping_status"] != "mapped":
            raise ValueError(f"{r.ticker} 的标签依据的规则映射尚未核准，不能用于正式样本")
        want.append(_entry(r, basis))
    order = lambda rows: sorted(json.dumps(x, sort_keys=True) for x in rows)  # noqa: E731
    if order(source["rules"]) != order(want):
        raise ValueError("标签所附的规则依据与样本的规则历史不符")
    return Vault(labels, d.universe())


def _read(path: Path, what: str):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{what}不可用: {type(e).__name__}") from None


def _sha(path: Path) -> str:
    return sha256(path.read_bytes())
