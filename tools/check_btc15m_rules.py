"""KXBTC15M 的规则映射核对：用公开目录里已结算的合约，逐规则指纹给出份数。输出不含价格与指数数值。

只核对交易所自己公布的三项是否自洽：最终值不低于目标价时结果应为 YES，否则为 NO。相等的另列，用来验证“不低于”含等号。
它不读 BRTI，不验证窗口端点与舍入（见 tools/reconcile_btc15m.py），也不等于批准映射。

目录由 python -m kqr.ingest --environment prod --series KXBTC15M --data-dir <目录> 采集。范围按收盘时刻，含终点、不含起点；登记中的盲测时段不要放进来：
  python tools/check_btc15m_rules.py --catalog-dir <目录> --from 2026-04-30T04:00:00Z --to 2026-12-22T00:00:00Z

contradictions 为结果与公布值相反的合约；unpublished 为缺最终值或目标价、无从核对的；skipped 为没有取用的份数与原因。unregistered 为没有登记的指纹，这类合约查询不到定义。
退出码：0 目录有一次走到底的采集，范围内每份合约的指纹都有登记、都取用了、没有相反的；3 其中任一不满足；1 输入不可用。
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from reconcile_btc15m import SERIES, instant, one_environment, settled, version  # noqa: E402

from kqr.catalog.mappings import APPROVALS  # noqa: E402
from kqr.catalog.markets import PageError, market_rows  # noqa: E402
from kqr.catalog.rules import DefinitionInvalid, template  # noqa: E402
from kqr.core.canonical import FIXED  # noqa: E402
from kqr.ingest.catalog import SIDES, verify_runs  # noqa: E402
from kqr.ingest.segments import SegmentReader, StoreFailed  # noqa: E402

NS = 10**9


def fingerprints(records, source: str) -> dict[str, set[str]]:
    """各合约出现过的规则指纹。目录页不带结算源，按登记的来源计算；读不出规则的记为 unreadable。"""
    out = defaultdict(set)
    for rec in records:
        if rec["kind"] != "rest_page" or rec["path"] not in SIDES:
            continue
        try:
            rows = market_rows(rec["raw"])[0]
        except PageError:
            continue  # settled 另计
        for row in rows:
            try:
                out[row["ticker"]].add(template(row, {"settlement_sources": [{"name": source}]}).fingerprint)
            except DefinitionInvalid:
                out[row["ticker"]].add("unreadable")
    return out


def summary(catalog_dir: Path, first: int, last: int, approvals=APPROVALS) -> tuple[dict, bool]:
    reader = SegmentReader(catalog_dir)
    environment, known = one_environment(reader), [a for a in approvals if a.series_ticker == SERIES]
    (source,) = {a.rule.settlement_source for a in known}
    registered = {a.template_fingerprint: a.status for a in known}
    contracts, skipped = settled(reader.records(), first, last)
    prints, groups = fingerprints(reader.records(), source), defaultdict(Counter)
    span = {}
    for m in contracts:
        name = next(iter(prints[m.ticker])) if len(prints[m.ticker]) == 1 else "changed"
        g, (a, b) = groups[name], span.get(name, (m.close_s, m.close_s))
        span[name] = min(a, m.close_s), max(b, m.close_s)
        g["contracts"] += 1
        if m.result not in ("yes", "no"):
            g["other_results"] += 1
        elif not (FIXED.fullmatch(m.floor_strike_raw) and FIXED.fullmatch(m.expiration_value_raw)):
            g["unpublished"] += 1
        else:
            value, target = Decimal(m.expiration_value_raw), Decimal(m.floor_strike_raw)
            g["compared"] += 1
            g["contradictions"] += (value >= target) != (m.result == "yes")
            g[f"equal_{m.result}"] += value == target
    whole = any(v["chain_complete"] and v["start_proven"] and v["series"] == SERIES and v["began_at_ns"] > last * NS for v in verify_runs(reader.records()).values())
    out = {
        "environment": environment, "series": SERIES, "from_s": first, "to_s": last, "inputs": version(reader), "catalog_complete": whole, "damaged_spans": len(reader.damaged_spans()),
        "contracts": len(contracts), "skipped": dict(sorted(skipped.items())), "unregistered": sum(g["contracts"] for f, g in groups.items() if f not in registered),
        "fingerprints": {f: {"status": registered.get(f, "unregistered"), "first_close_s": span[f][0], "last_close_s": span[f][1], **{k: groups[f][k] for k in ("contracts", "compared", "contradictions", "equal_yes", "equal_no", "unpublished", "other_results")}} for f in sorted(groups)},
    }  # fmt: skip
    clean = whole and contracts and not out["damaged_spans"] and not skipped and not out["unregistered"] and not any(g["contradictions"] for g in groups.values())
    return out, bool(clean)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="按规则指纹核对 KXBTC15M 的结果、最终值与目标价，只输出份数")
    p.add_argument("--catalog-dir", required=True, type=Path)
    p.add_argument("--from", dest="first", required=True)
    p.add_argument("--to", dest="last", required=True)
    a = p.parse_args(argv)
    first, last = instant(a.first), instant(a.last)
    if first is None or last is None or first % NS or last % NS or first >= last:
        p.error("--from 与 --to 须为带时区的整秒，且前者在先")
    try:
        out, clean = summary(a.catalog_dir, first // NS, last // NS)
    except (OSError, ValueError, StoreFailed) as e:
        print(f"输入不可用：{e}", file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if clean else 3


if __name__ == "__main__":
    sys.exit(main())
