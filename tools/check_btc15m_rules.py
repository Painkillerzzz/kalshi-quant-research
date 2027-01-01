"""KXBTC15M 的规则映射核对：用公开目录里已结算的合约，逐规则指纹给出份数。输出不含价格与指数数值。

只核对交易所自己公布的三项是否自洽：最终值不低于目标价时结果应为 YES，否则为 NO。相等的另列，用来验证“不低于”含等号。
它不读 BRTI，不验证窗口端点与舍入（见 tools/reconcile_btc15m.py），也不等于批准映射。

目录与参考数据各用一个目录，由以下两条采集。范围按收盘时刻，含终点、不含起点；登记中的盲测时段不要放进来：
  python -m kqr.ingest --environment prod --series KXBTC15M --data-dir <目录>
  python -m kqr.ingest.reference --environment prod --series KXBTC15M --data-dir <参考> --once
  python tools/check_btc15m_rules.py --catalog-dir <目录> --reference-dir <参考> --from 2026-04-30T04:00:00Z --to 2026-12-22T00:00:00Z

只统计一次采集：范围终点之后才开始、走到底的各次中最晚的那次（run），且只读它最终有效的页（pages_sha256 为各页引用的摘要）。其他页的观察另列 outside_run，不计入各指纹：observed 为其中见到的范围内合约，final 为已有终态的；missing 为这次采集没有的，moved 为是否在范围内两边说法不一的，changed 为两边终态内容不同的，unreadable 为读不出的页或所属系列不明的行，payout_contradictions、payout_unreadable 为其中任一份终态的支付与它自己的结果相反或读不出的合约，所选采集缺支付时同样列出。同一合约从在售到终态的正常推进、重复翻页都不算不一致。走到底只说明开始时已存在的市场至少见到一次，不证明全集无漏。
登记按环境、系列、指纹、条款摘要四项核对。结算源与条款取参考目录中最近的一份，说明的是采集当时，不证明合约上市时的版本。
contradictions 为结果与公布值相反的合约；payout_matches、payout_contradictions、payout_missing、payout_unreadable 为公布的每份支付（YES 应为 1 美元，NO 应为 0）相符、相反、没有提供、不是至多四位小数的定点文本（如 JSON 数字、空串）的份数，一份合约可以同时计入后两种异常，只核对公布字段，不证明账户到账；unpublished 为缺最终值或目标价、无从核对的；other_results 为非 YES、NO 的终态；skipped 为没有取用的份数与原因。unregistered 为四项没有登记的合约，查询不到定义。
退出码：0 有这样一次采集，其他页没有与它不一致的观察（outside_run 除 observed、final 外都为零），范围内每份合约都有登记、都取用了、结果都是 YES 或 NO，且结果与支付都没有相反或读不出的（支付没有提供的只计数），每个指纹都有可核对的合约；3 其中任一不满足；1 输入不可用。
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from reconcile_btc15m import SERIES, instant, number, one_environment, second, settled, version  # noqa: E402

from kqr.catalog.mappings import APPROVALS  # noqa: E402
from kqr.catalog.markets import PageError, market_rows  # noqa: E402
from kqr.catalog.rules import DefinitionInvalid, template  # noqa: E402
from kqr.core.canonical import FIXED, digest, fixed, loads  # noqa: E402
from kqr.ingest.catalog import SIDES, verify_runs  # noqa: E402
from kqr.ingest.segments import SegmentReader, StoreFailed  # noqa: E402

NS = 10**9


def reference(reader: SegmentReader) -> tuple[dict, dict]:
    """最近一份系列页，与它所指条款文件最近一次的摘要。"""
    page, terms = None, {}
    for rec in reader.records():
        if rec["kind"] == "rest_page" and rec["path"] == f"/series/{SERIES}":
            page = rec
        elif rec["kind"] == "contract_terms":
            terms[rec["url"]] = rec
    row = loads(page["raw"]).get("series") if page else None
    if not isinstance(row, dict) or row.get("ticker") != SERIES or row.get("contract_terms_url") not in terms:
        raise ValueError("参考目录缺少系列页，或缺少它所指的条款")
    found = terms[row["contract_terms_url"]]
    return row, {"sha256": found["blob_sha256"], "received_at_ns": found["received_at_ns"], "series_page": page["raw_ref"]}


def fingerprints(records, series: dict) -> dict[str, set[str]]:
    """各合约出现过的规则指纹，读不出规则的记为 unreadable。"""
    out = defaultdict(set)
    for rec in records:
        try:
            rows = market_rows(rec["raw"])[0]
        except PageError:
            continue  # settled 另计
        for row in rows:
            try:
                out[row["ticker"]].add(template(row, series).fingerprint)
            except DefinitionInvalid:
                out[row["ticker"]].add("unreadable")
    return out


def observed(records, first: int, last: int) -> tuple[dict[str, tuple[set, set, set]], int]:
    """合约代码 →（是否在范围内的各种说法, 各种终态内容, 各份终态公布的（结果, 支付）），以及读不出的页与系列不明的行数。收盘时刻读不出的，说法为 None；支付没有提供的不列，读不出的为 None。"""
    out, unreadable = {}, 0
    for rec in records:
        try:
            rows = market_rows(rec["raw"])[0]
        except PageError:
            unreadable += 1
            continue
        for row in rows:
            ours = [str(row.get(k)).partition("-")[0] == SERIES for k in ("ticker", "event_ticker")]
            if not all(ours):
                unreadable += any(ours)
                continue
            inside, finals, paid = out.setdefault(row["ticker"], (set(), set(), set()))
            closes = second(row.get("close_time"))
            inside.add(None if closes is None else first < closes <= last)
            if row.get("result") and row.get("status") == "finalized":
                finals.add((second(row.get("open_time")), closes, number(row.get("floor_strike")), number(row.get("expiration_value")), str(row["result"]), instant(row.get("settlement_ts"))))
                if row.get("settlement_value_dollars") is not None:  # 接口只允许缺失或 null 表示没有提供，空串按读不出处理
                    paid.add((str(row["result"]), dollars(row["settlement_value_dollars"])))
    return out, unreadable


def dollars(raw) -> int | None:
    """支付的原文，以万分之一美元计。须是至多四位小数的定点字符串；先核对原始类型，不经过任何规范化。"""
    try:
        return fixed(raw, 4) if type(raw) is str and len(raw.partition(".")[2]) <= 4 else None
    except ValueError:
        return None


def payout(published: set[tuple[str, int | None]]) -> set[str]:
    """各份终态公布的支付与它自己的结果是否相符。既有读不出的又有相反的，两项都计；YES、NO 以外的结果没有既定支付，不在此判断。"""
    told = {(r, v) for r, v in published if r in ("yes", "no")}
    if not told:
        return {"payout_missing"}
    bad = {"payout_unreadable" if v is None else "payout_contradictions" for r, v in told if v != (10_000 if r == "yes" else 0)}
    return bad or {"payout_matches"}


def compare(chain: dict, other: dict, unreadable: int) -> dict:
    """其他页的观察与所选采集逐合约对照。只说明两边是否一致，不证明全集无漏。"""
    near = {t: v for t, v in other.items() if v[0] != {False} or t in chain and chain[t][0] != {False}}
    return {
        "observed": len(near), "final": sum(bool(v[1]) for v in near.values()), "missing": sum(t not in chain for t in near),
        "moved": sum(t in chain and chain[t][0] != v[0] for t, v in near.items()), "changed": sum(bool(t in chain and v[1] and chain[t][1] and v[1] != chain[t][1]) for t, v in near.items()), "unreadable": unreadable,
        **{k: sum(k in payout(v[2]) for v in near.values()) for k in ("payout_contradictions", "payout_unreadable")},
    }  # fmt: skip


def summary(catalog_dir: Path, reference_dir: Path, first: int, last: int, approvals=APPROVALS) -> tuple[dict, bool]:
    reader, other = SegmentReader(catalog_dir), SegmentReader(reference_dir)
    environment, (series, terms) = one_environment(reader, other), reference(other)
    registered = {a.template_fingerprint: a.status for a in approvals if (a.environment, a.series_ticker, a.terms_sha256) == (environment, SERIES, terms["sha256"])}
    whole = {k: v for k, v in verify_runs(reader.records()).items() if v["chain_complete"] and v["start_proven"] and v["series"] == SERIES and v["began_at_ns"] > last * NS}
    run = max(whole, key=lambda k: (whole[k]["began_at_ns"], k), default=None)
    pages = [ref for side in SIDES for ref in whole[run]["pages"][side]] if run else []
    chosen = set(pages)
    chain = [r for r in reader.records() if r.get("raw_ref") in chosen]
    contracts, skipped = settled(chain, first, last)
    others = (r for r in reader.records() if r["kind"] == "rest_page" and r["path"] in SIDES and r["raw_ref"] not in chosen)
    seen = observed(chain, first, last)[0]
    outside = compare(seen, *observed(others, first, last))
    prints, groups, span = fingerprints(chain, series), defaultdict(Counter), {}
    for m in contracts:
        name = next(iter(prints[m.ticker])) if len(prints[m.ticker]) == 1 else "changed"
        g, (a, b) = groups[name], span.get(name, (m.close_s, m.close_s))
        span[name] = min(a, m.close_s), max(b, m.close_s)
        g["contracts"] += 1
        if m.result in ("yes", "no"):
            g.update(payout(seen[m.ticker][2]))
        if m.result not in ("yes", "no"):
            g["other_results"] += 1
        elif not (FIXED.fullmatch(m.floor_strike_raw) and FIXED.fullmatch(m.expiration_value_raw)):
            g["unpublished"] += 1
        else:
            value, target = Decimal(m.expiration_value_raw), Decimal(m.floor_strike_raw)
            g["compared"] += 1
            g["contradictions"] += (value >= target) != (m.result == "yes")
            g[f"equal_{m.result}"] += value == target
    out = {
        "environment": environment, "series": SERIES, "from_s": first, "to_s": last, "inputs": version(reader), "reference": version(other), "terms": terms, "damaged_spans": len(reader.damaged_spans()) + len(other.damaged_spans()),
        "run": run and {"run_id": run, "began_at_ns": whole[run]["began_at_ns"], "pages": len(pages), "pages_sha256": digest(pages)}, "outside_run": outside,
        "contracts": len(contracts), "skipped": dict(sorted(skipped.items())), "unregistered": sum(g["contracts"] for f, g in groups.items() if f not in registered),
        "fingerprints": {f: {"status": registered.get(f, "unregistered"), "first_close_s": span[f][0], "last_close_s": span[f][1], **{k: groups[f][k] for k in ("contracts", "compared", "contradictions", "equal_yes", "equal_no", "unpublished", "other_results", "payout_matches", "payout_contradictions", "payout_missing", "payout_unreadable")}} for f in sorted(groups)},
    }  # fmt: skip
    clean = contracts and not (out["damaged_spans"] or skipped or any(v for k, v in outside.items() if k not in ("observed", "final")) or out["unregistered"]) and all(g["compared"] and not any(g[k] for k in ("contradictions", "other_results", "payout_contradictions", "payout_unreadable")) for g in groups.values())
    return out, bool(clean)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="按规则指纹核对 KXBTC15M 的结果、最终值与目标价，只输出份数")
    p.add_argument("--catalog-dir", required=True, type=Path)
    p.add_argument("--reference-dir", required=True, type=Path)
    p.add_argument("--from", dest="first", required=True)
    p.add_argument("--to", dest="last", required=True)
    a = p.parse_args(argv)
    first, last = instant(a.first), instant(a.last)
    if first is None or last is None or first % NS or last % NS or first >= last:
        p.error("--from 与 --to 须为带时区的整秒，且前者在先")
    try:
        out, clean = summary(a.catalog_dir, a.reference_dir, first // NS, last // NS)
    except (OSError, ValueError, StoreFailed) as e:
        print(f"输入不可用：{e}", file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if clean else 3


if __name__ == "__main__":
    sys.exit(main())
