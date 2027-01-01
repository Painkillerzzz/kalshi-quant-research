"""逐份复算 KXBTC15M 的结算值，在录制机器上离线运行。输出只有份数与是否一致，不含任何价格或指数数值，可以转述。

读两个目录：指数历史回补（kqr.external.cfbench_history）与公开目录采集（kqr.ingest）。口径判定在 kqr.models.btc15m.reconcile。

inputs 给出两个目录的输入版本，样本外复验之前须先记下口径与这两个版本。

用法（范围按收盘时刻，含终点、不含起点）：
  python tools/reconcile_btc15m.py --index-dir <回补目录> --catalog-dir <目录采集> --from 2030-01-01T00:00:00Z --to 2030-01-20T00:00:00Z
先用一段确定口径。多种口径并列相符时 verdict 为 ambiguous，不挑选。再用从未看过的另一段加 --frozen <取点,端点,舍入> 复验。复验只报告该口径，免得又拿样本外数据去挑。
复验之前先加 --check-inputs 跑一遍：完整性的判断与正式复算相同，但不报告任何相符、不符或异常的份数，退出码 0 只表示样本完整，3 表示不完整。齐全后再登记并正式复算，中间不再写入目录，以 inputs 相同为证。
首份的开盘窗口与末份的收盘秒所在的小时都须已回补，即使冻结的口径不用收盘那一秒：终点恰为整点时，要多回补一小时。

异常比例为 anomalous_contracts / anomaly_denominator，分子按合约去重。contracts 是取用的份数，compared 是结算值真正比过的份数。sample_complete 要求每个应有的刻钟恰有一份合约，范围内出现过的合约份份比过结算值与目标价，且没有损坏段；不满足时不给分母，比例不可引用。
交易所每周四美东 03:00 至 05:00 例行维护（kqr.plan.maintenance，官方公布，与采到什么无关）。开盘到收盘整段都在其中的刻钟是候选，计入 quarters_in_maintenance，其中已有的合约照常取用并计入 contracts_in_maintenance。没有合约的分三级，只有最后一级不要求有合约，其余仍算缺：
- 日历只说明暂停交易，不说明没有挂牌，单凭它不豁免。
- quarters_unobserved：市场目录有一次完整的采集（verify_runs 判为完整、每页条数为正、各行都属本系列，且在收盘一小时之后才开始），并且没有一页提到其间的合约。这只是没有见到，不豁免。
- quarters_confirmed_unlisted：在上一级之外，另有 --absence-dir 的独立证据证实没有挂牌（见 kqr.ingest.absence）：按代码点查为 404、两侧对照查得到，且事件枚举与市场目录在整个范围内逐个一致。没有通过的原因见 absence_problems。
只有一部分在维护内的刻钟仍是应有。
没有一份合约比过时样本不完整，也没有分母。
未回补或尚未齐全的小时计入 index_not_fetched，不算不相符。历史为每秒五点，实时为每秒一点：两者的整秒点是同一口径，即 last,close_inclusive 或 first,close_exclusive。

退出码：0 口径确定（或冻结的口径逐份相符）、样本完整，没有异常或损坏段；3 其中任一不满足；1 输入不可用，两个目录不属同一环境，或读取期间目录有变化（停止写入或复制一份后再运行）。
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.catalog.markets import PageError, market_rows  # noqa: E402
from kqr.core.canonical import FIXED, utc_ns  # noqa: E402
from kqr.external.cfbench_history import HOUR, read  # noqa: E402
from kqr.ingest.absence import MARGIN, event_name, paused, prove  # noqa: E402
from kqr.ingest.catalog import SIDES, verify_runs  # noqa: E402
from kqr.ingest.segments import SegmentReader, StoreFailed  # noqa: E402
from kqr.models.btc15m.reconcile import CANDIDATES, Candidate, Settled, reconcile  # noqa: E402

SERIES, QUARTER, NS = "KXBTC15M", 900, 10**9
# --check-inputs 可以输出的项，逐项列明：新增的项默认不输出，免得带出相符与否
READINESS = ("series", "environment", "damaged_segments", "inputs", "mode", "quarters", "quarters_in_maintenance", "quarters_unobserved", "quarters_confirmed_unlisted", "absence_problems", "contracts_in_maintenance", "contracts",
             "index_not_fetched", "skipped", "unusable", "sample_complete", "covers_every_quarter", "quarters_missing", "contracts_repeated_or_off_quarter", "contracts_of_other_length")  # fmt: skip


def instant(text) -> int | None:
    try:
        return utc_ns(text) if isinstance(text, str) else None
    except (ValueError, OverflowError):
        return None


def second(text) -> int | None:
    """整秒的时刻，否则为空。"""
    ns = instant(text)
    return None if ns is None or ns % NS else ns // NS


def number(value) -> str:
    """公布数字的原文，只去掉小数末尾的零；60000 与 60000.00 是同一个值。

    按文本处理，不用 Decimal 运算：运算先舍入到上下文精度，超长的非零尾数会在核对之前消失。先认出整段是合规的定点文本才去零，其余原样保留，由复算判为不可用。
    """
    text = "" if value is None else format(value, "f") if isinstance(value, Decimal) else str(value)
    return text.rstrip("0").rstrip(".") if FIXED.fullmatch(text) and "." in text else text


def settled(records, first: int, last: int) -> tuple[list[Settled], Counter]:
    """收盘时刻在 (first, last] 内的已结算合约，每个代码至多一份，以及没有取用的份数与原因。

    只认终态：两个接口都须 status 为 finalized、有结果，且 settlement_ts 不早于收盘、不晚于收到该页的本机时刻（不留时钟余量，过后再采即可）。先 determined、amended 再 finalized 是正常演进，只用终态。
    终态内容前后不同，或到了终态又退回，无从判断哪份为准，一律不取用。
    """
    seen, early, heard, skipped = {}, set(), {}, Counter()
    for rec in sorted((r for r in records if r["kind"] == "rest_page" and r["path"] in ("/markets", "/historical/markets")), key=lambda r: (r["received_at_ns"], r["ingest_seq"])):
        try:
            rows, _ = market_rows(rec["raw"])
        except PageError:
            skipped["unreadable_page"] += 1
            continue
        for row in rows:
            ours = [str(row.get(k)).partition("-")[0] == SERIES for k in ("ticker", "event_ticker")]
            if not all(ours):
                skipped["series_unclear"] += any(ours)  # 两个代码所指系列不同，不猜
                continue
            said = seen.setdefault(row["ticker"], [])
            opens, closes, paid = second(row.get("open_time")), second(row.get("close_time")), instant(row.get("settlement_ts"))
            decided = str(row.get("result") or "")
            if decided and row.get("status") == "finalized":
                version = (opens, closes, number(row.get("floor_strike")), number(row.get("expiration_value")), decided, paid)
                heard[row["ticker"]] = rec["received_at_ns"]
            else:
                version = (opens, closes)  # 还可能变，内容不参与比较。determined 与 amended 也有结果，但仍可争议或改判
                if decided:
                    early.add(row["ticker"])
            if not said or said[-1] != version:
                said.append(version)
    out = []
    for ticker, versions in sorted(seen.items()):
        if not any(end is None or first < end <= last for _, end, *_ in versions):
            continue
        final = [v for v in versions if len(v) > 2]
        if not final:
            skipped["not_final" if ticker in early else "not_settled"] += 1
        elif len(final) > 1 or versions[-1] != final[0]:
            skipped["published_conflict"] += 1
        elif None in final[0][:2]:
            skipped["unreadable_time"] += 1
        elif final[0][-1] is None or not final[0][1] * NS <= final[0][-1] <= heard[ticker]:
            skipped["not_final"] += 1  # 自称终态，但结算时刻缺失、早于收盘，或晚于最后一次收到它的本机时刻
        else:
            out.append(Settled(ticker, *final[0][:5]))
    return out, +skipped


def fetched(pages, contracts: list[Settled]) -> tuple[list[tuple[int, str]], list[Settled], int]:
    """各窗口所需的点、所需小时都抓取过的合约、因有小时未抓取而排除的份数。抓取过但为空或不可用的小时不排除，由复算记为缺数。"""
    ends = {s for m in contracts for s in (m.open_s, m.close_s)}
    wanted = {s for e in ends for s in range(e - 60, e + 1)}
    hours, points = set(), []
    for p in pages:
        hours.add(p.start_s)
        points += [(ms, v) for ms, v in p.points or () if ms // 1000 in wanted]
    needed = lambda m: {s // HOUR * HOUR for e in (m.open_s, m.close_s) for s in (e - 60, e)}  # noqa: E731
    kept = [m for m in contracts if needed(m) <= hours]
    return points, kept, len(contracts) - len(kept)


def unobserved(records, quiet: set[int], first: int, last: int) -> tuple[set[int], dict[str, int] | None]:
    """(quiet 中完整目录没有见到合约的刻钟, 范围内见到的全部事件与收盘)。没有见到不等于没有挂牌。有合约的收盘或归属说不清时第二项为空。"""
    began, closes, odd = [], {}, set()
    for rec in records():
        if rec["kind"] != "rest_page" or rec["path"] not in SIDES:
            continue
        limit = rec["params"].get("limit")
        if type(limit) is not int or limit < 1:
            odd.add(rec.get("run_id"))  # 一页也不要的请求不能当作没有的证据
        try:
            rows = market_rows(rec["raw"])[0]
        except PageError:
            return set(), None
        for row in rows:
            ours = [str(row.get(k)).partition("-")[0] == SERIES for k in ("ticker", "event_ticker")]
            if not all(ours):
                odd.add(rec.get("run_id"))
            if any(ours):
                closes.setdefault(str(row.get("event_ticker")), set()).add(second(row.get("close_time")))
    for name, v in verify_runs(records()).items():
        if v["chain_complete"] and v["start_proven"] and v["series"] == SERIES and name not in odd:
            began.append(v["began_at_ns"])
    if any(None in c or len(c) > 1 for c in closes.values()):
        return set(), None
    known = {e: c for e, (c,) in closes.items() if first < c <= last}
    return {q for q in quiet if any((q + MARGIN) * NS <= t for t in began) and event_name(SERIES, q) not in closes and not any(q - QUARTER < c <= q for c in known.values())}, known


def one_environment(*readers: SegmentReader) -> str:
    """两个目录的全部段须来自同一环境，否则不能互相核对。"""
    seen = {next(iter(r.segment(n)))["environment"] if n else None for r in readers for n in r.segments or [None]}
    if len(seen) != 1 or not seen <= {"prod", "demo", "synthetic"}:
        raise ValueError("环境缺失或不一致")
    return seen.pop()


def version(reader: SegmentReader) -> dict:
    """输入版本。段以内容摘要命名且不可变，全部段名的摘要即可确定这次读了什么。"""
    return {"segments": len(reader.segments), "sha256": hashlib.sha256("\n".join(sorted(reader.segments)).encode()).hexdigest()}


def summary(index_dir: Path, catalog_dir: Path, first: int, last: int, frozen: Candidate | None = None, absence_dir: Path | None = None, inputs_only: bool = False) -> tuple[dict, bool]:
    catalog, history = SegmentReader(catalog_dir), SegmentReader(index_dir)
    sources = [(catalog_dir, catalog), (index_dir, history)]
    if absence_dir:
        sources.append((absence_dir, absence := SegmentReader(absence_dir)))
    environment, damaged = one_environment(*(r for _, r in sources)), sum(len(r.damaged_spans()) for _, r in sources)
    contracts, skipped = settled(catalog.records(), first, last)
    points, kept, unfetched = fetched(read(index_dir), contracts)
    quiet = paused(first, last)
    unseen, known = unobserved(catalog.records, quiet, first, last) if quiet else (set(), None)
    # 日历只给出候选，目录走完也只说明没有见到；另有独立的事件证据才算证实没有挂牌
    nothing, problems = prove(absence.records(), SERIES, quiet, known, first, last) if absence_dir and quiet and known is not None else (set(), ["no_evidence" if known is not None else "market_list_unclear"] if quiet else [])
    nothing &= unseen
    # read 自行列出段。段只增不改，读完再列一次，两次相同才说明结果出自所报的版本
    if any(version(SegmentReader(d)) != version(r) or len(SegmentReader(d).damaged_spans()) != len(r.damaged_spans()) for d, r in sources):
        raise ValueError("读取期间目录有变化")
    r = reconcile(points, kept)
    name = lambda c: ",".join((c.sampling, c.endpoint, c.rounding))  # noqa: E731
    chosen = frozen or r.determined
    row = r.rows[chosen] if chosen else None
    complete = bool(kept) and not r.unusable and not any(v.unresolved for v in r.rows.values())
    verdict = "holdout" if frozen else "unique" if r.determined else "incomplete" if not complete else "ambiguous" if r.consistent else "none_fits"
    # 逐个刻钟核对，不比总数：缺一份与多一份不能相抵
    grid, got = Counter(range(first + QUARTER, last + 1, QUARTER)), Counter(m.close_s for m in kept)
    odd_span = sum(m.close_s - m.open_s != QUARTER for m in kept)
    missing, extra = sum(q not in nothing for q in grid - got), (got - grid).total()
    whole = not (missing or extra or odd_span)
    # 范围内出现过的合约须份份可比。同刻钟另有正常合约，也不能掩盖一份有争议或没取用的
    unused = sum(skipped.values()) + unfetched
    # 取用了也未必比过：公布值不能用，或窗口缺点。按所用口径数，口径未定时取各口径中最少的
    judged = [row] if row else list(r.rows.values())
    compared = min(v.matched + v.mismatched for v in judged)
    full = bool(kept) and whole and not unused and not damaged and compared == len(kept) and not any(v.target_unresolved for v in judged)
    agrees = bool(row and kept and not r.unusable and not row.unresolved and not row.mismatched)
    odd = len(r.result_anomalies | row.target_anomalies) if row else None  # 去重后的份数，冻结口径时 Report 不给出
    out = {
        "series": SERIES, "environment": environment, "damaged_segments": damaged, "inputs": {"index": version(history), "catalog": version(catalog), "absence": version(absence) if absence_dir else None}, "mode": "holdout" if frozen else "selection", "quarters": (last - first) // QUARTER, "quarters_in_maintenance": len(quiet), "quarters_unobserved": len(unseen), "quarters_confirmed_unlisted": len(nothing), "absence_problems": problems, "contracts_in_maintenance": sum(got[q] for q in quiet), "contracts": len(contracts), "compared": compared,
        "index_not_fetched": unfetched, "skipped": dict(sorted(skipped.items())), "unusable": dict(r.unusable), "verdict": verdict, "convention": name(chosen) if chosen else None,
        "agrees_with_every_contract": agrees, "sample_complete": full, "covers_every_quarter": whole, "quarters_missing": missing, "contracts_repeated_or_off_quarter": extra, "contracts_of_other_length": odd_span, "result_mismatched": r.result_mismatched,
        "anomaly_items": r.result_mismatched + row.target_mismatched + row.target_unresolved if row else None, "anomalous_contracts": odd, "anomaly_denominator": len(kept) if row and full else None,  # 样本不完整时不给分母，免得没比过的合约冲淡比例
        "candidates": {
            name(c): {"matched": v.matched, "mismatched": v.mismatched, "unresolved": dict(v.unresolved), "target_mismatched": v.target_mismatched, "target_unresolved": v.target_unresolved}
            for c, v in r.rows.items() if frozen in (None, c)
        },
    }  # fmt: skip
    if inputs_only:  # 与正式复算同一套判断，只是不说相符与否。公布值是否可用、点是否齐全都与相符无关
        out = {k: out[k] for k in READINESS} | {"mode": "inputs_only", "comparable": compared, "target_comparable": min(len(kept) - sum(r.unusable.values()) - v.target_unresolved for v in judged)}
        return out, full
    return out, agrees and full and odd == 0


def convention(text: str) -> Candidate:
    found = [c for c in CANDIDATES if (c.sampling, c.endpoint, c.rounding) == tuple(text.split(","))]
    if not found:
        raise argparse.ArgumentTypeError("须为 取点,端点,舍入，例如 last,close_inclusive,half_up")
    return found[0]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="逐份复算 KXBTC15M 的结算值，只输出份数")
    p.add_argument("--index-dir", required=True, type=Path)
    p.add_argument("--catalog-dir", required=True, type=Path)
    p.add_argument("--absence-dir", type=Path, help="kqr.ingest.absence 的取证目录；不给则维护时段一律不豁免")
    p.add_argument("--from", dest="first", required=True)
    p.add_argument("--to", dest="last", required=True)
    p.add_argument("--frozen", type=convention, help="已冻结的口径，用于样本外复验")
    p.add_argument("--check-inputs", action="store_true", help="只查数据是否齐全，不报告相符与否；样本外复验之前先跑")
    a = p.parse_args(argv)
    first, last = second(a.first), second(a.last)
    if first is None or last is None or first % QUARTER or last % QUARTER or first >= last:
        p.error("--from 与 --to 须为整刻钟且先后有序")
    try:
        out, good = summary(a.index_dir, a.catalog_dir, first, last, a.frozen, a.absence_dir, a.check_inputs)
    except (OSError, ValueError, KeyError, TypeError, StoreFailed) as e:
        print(f"输入不可用：{type(e).__name__}", file=sys.stderr)  # 不转述内容，免得带出数值
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if good else 3


if __name__ == "__main__":
    sys.exit(main())
