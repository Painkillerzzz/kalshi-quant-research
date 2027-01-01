"""重建时读取全部段的多进程实现。结果与 judge_frames、quality_report 等单进程函数逐项相同，与进程数无关。

逻辑上分两个阶段：先逐段核对并抽出摘要，再按订阅分组推进状态。各段、各组互不依赖，因此可以分给多个进程；
汇总一律按段的先后与订阅的先后进行。

这不等于每段恰好读两次。第二阶段每组各读一次所属段，几组共用的段读几次；序号倒退、疑似重复、损坏区间终点落在段内的段
还各要多读一次。实际次数记在 Scan.reads。
"""

import json
import lzma
import multiprocessing
import re
from bisect import bisect_right
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from kqr.core.canonical import sha256
from kqr.ingest.evidence import summary
from kqr.ingest.segments import PACKED_HEAD, SegmentReader, open_segment, read_sealed, restored
from kqr.standard.continuity import FrameVerdicts, _frame_key, _frame_market, group_verdicts
from kqr.standard.quality import Connections, Setbacks, _Lane, _replay
from kqr.standard.relay import Audit, claim_in
from kqr.standard.trades import may_trade

FRAME = re.compile(rb'\{"kind":"ws_frame",[^{}\\]*?"connection_instance_id":"([^"\\]*)"')


class Pool:
    """按提交次序给出结果；未取走的结果至多积压两倍进程数。jobs 为 1 时在本进程内执行同一批函数。"""

    def __init__(self, jobs: int):
        if type(jobs) is not int or jobs < 1:
            raise ValueError("进程数须为正整数")
        self.jobs, self._pool = jobs, None

    def __enter__(self):
        if self.jobs > 1:
            self._pool = ProcessPoolExecutor(self.jobs, mp_context=multiprocessing.get_context("spawn"))
        return self

    def __exit__(self, *_) -> None:
        if self._pool:
            self._pool.shutdown(cancel_futures=True)

    def map(self, fn, tasks):
        if not self._pool:
            yield from (fn(*t) for t in tasks)
            return
        waiting = deque()
        for t in tasks:
            waiting.append(self._pool.submit(fn, *t))
            if len(waiting) >= 2 * self.jobs:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


@dataclass
class Part:
    """一段的摘要。"""

    size: int  # 存放的字节数
    content: int  # 原文的字节数
    stored: str  # 核对时所读文件的摘要，再次读取时据此确认没有变化
    evidence: tuple  # 见 evidence.summary
    others: list  # 推送帧以外的全部记录
    trades: list  # 可能是成交的推送帧
    claims: list  # 推送帧中的市场判定 (采集序号, 判定, 引用)
    streams: dict  # 帧键去掉序号 → (首个序号, 最小, 最大)
    suspects: set  # 本段内序号没有增长的帧键
    times: tuple | None  # 收到时刻的最小与最大
    steps: list  # 按次序：连接打开的记录，或其间各连接在报告时段内的帧数 {连接: 帧数}
    frames: dict  # 段内出现的连接 → 帧数。没有帧只有打开、关闭或事件的连接记为零
    opens: bool  # 有连接在本段打开
    clock: Setbacks  # 本段内的时钟回拨


def _stored(root: Path, name: str) -> tuple[bytes, bool]:
    f, packed = open_segment(root, name)
    with f:
        return f.read(), packed


def scan(root: Path, name: str, start: int, end: int) -> Part:
    stored, packed = _stored(root, name)
    out = Part(len(stored), 0, sha256(stored), (), [], [], [], {}, set(), None, [], {}, False, Setbacks())
    low = high = None

    def sized(n):
        out.content = n

    def rows():
        nonlocal low, high
        counts = None
        for rec in read_sealed(name, stored, packed, sized):
            at, c = rec.get("received_at_ns") or 0, rec.get("connection_instance_id")
            out.clock.saw(rec)
            low, high = (at, at) if low is None else (min(low, at), max(high, at))
            if rec["kind"] == "ws_frame":
                out.frames[c] = out.frames.get(c, 0) + 1
                if start <= at < end:
                    if counts is None:
                        out.steps.append(counts := {})
                    counts[c] = counts.get(c, 0) + 1
                if may_trade(rec):
                    out.trades.append(rec)
                if said := claim_in(rec):
                    out.claims.append((rec["ingest_seq"], said, rec["raw_ref"]))
                if key := _frame_key(rec):
                    stream, seq = key[:4], key[4]
                    if (seen := out.streams.get(stream)) is None:
                        out.streams[stream] = seq, seq, seq
                    elif seq <= seen[2]:
                        out.suspects.add(key)
                        out.streams[stream] = seen[0], min(seen[1], seq), seen[2]
                    else:
                        out.streams[stream] = seen[0], seen[1], seq
            else:
                out.others.append(rec)
                out.frames.setdefault(c, 0)
                if rec["kind"] == "ws_open":
                    out.steps.append(rec)
                    out.opens, counts = True, None
            yield rec

    out.evidence = summary(rows())
    out.times = None if low is None else (low, high)
    return out


def _again(root: Path, name: str, known: str, wanted, used: list):
    """再次读取已核对过的段，给出其中属于所需连接的推送帧，以及全部其他记录。

    存放的字节与核对时相同即不再逐行核对；期间恰被压缩替换的，由读到的字节还原后按段名重新核对。
    不需要的帧不解析，这是第二遍快的原因。used 收下这一次读到的存放字节数，每次调用恰好整段读取一次。
    """
    stored, packed = _stored(root, name)
    used.append(len(stored))
    if sha256(stored) != known:
        lines = BytesIO(restored(name, stored, packed))
    elif packed:
        lines = BytesIO(lzma.decompress(stored))
        if lines.readline() != PACKED_HEAD:
            raise AssertionError("已核对的压缩段没有开头")
    else:
        lines = BytesIO(stored)
    header = json.loads(lines.readline())
    extra = {"environment": header["environment"], "recorder_instance_id": header["recorder_instance_id"]}
    for i, line in enumerate(lines, 1):
        if (m := FRAME.match(line)) and m[1].decode() not in wanted:
            continue
        rec = json.loads(line)
        if rec.get("raw_sha256") == "":  # 压缩存放时留空
            rec["raw_sha256"] = sha256(rec["raw"])
        yield {**rec, **extra, "raw_ref": f"{name}:{i}"}


def _keys_up_to(root: Path, name: str, known: str, limits: dict) -> tuple[set, int]:
    used = []
    keys = (_frame_key(r) for r in _again(root, name, known, {s[2] for s in limits}, used))
    return {k for k in keys if k and k[4] <= limits.get(k[:4], k[4] - 1)}, sum(used)


def _collect(root: Path, name: str, known: str, keys: set) -> tuple[list, int]:
    used = []
    rows = [(key, (r["raw_sha256"], r["raw_ref"], _frame_market(r), r["received_at_ns"], r["ingest_seq"]))
            for r in _again(root, name, known, {k[2] for k in keys}, used) if (key := _frame_key(r)) in keys]  # fmt: skip
    return rows, sum(used)


def _advance(root: Path, segments: list, mine: set, connections: list, *args) -> tuple[list, int]:
    used = []
    records = lambda: (r for name, known in segments for r in _again(root, name, known, mine, used))  # noqa: E731
    return [(i, lane) for i, lane in enumerate(_replay(records, connections, *args, mine=mine)) if lane is not None], sum(used)


class Scan:
    """第一遍的汇总，以及由它得到的帧判定、连接与各路重算。"""

    def __init__(self, pool: Pool, reader: SegmentReader, start: int, end: int, others, trades):
        """others、trades 接收按次序给出的记录，写到内存以外。"""
        self.pool, self.reader, self.start, self.end = pool, reader, start, end
        self._sinks = others, trades
        self._parts = {}  # 段名 → 去掉记录本身的摘要
        self._connections, self._clock, self._audit = Connections(), Setbacks(), Audit()
        self.reads = Counter()  # 段名 → 整段读取次数，含核对那一次
        self.stored_bytes = 0  # 历次整段读取时文件的实际字节数之和，期间被压缩替换的按替换后的大小计

    def evidence(self):
        """供 verify_evidence 逐段核对；同时完成第一遍。"""
        names = self.reader.segments
        for name, part in zip(names, self.pool.map(scan, ((self.reader.root, n, self.start, self.end) for n in names)), strict=True):
            for sink, records in zip(self._sinks, (part.others, part.trades)):
                for r in records:
                    sink(r)
            for r in part.others:
                self._audit.saw(r)
            for c in part.claims:
                self._audit.claimed(*c)
            for step in part.steps:
                if step.get("kind") == "ws_open":
                    self._connections.opened(step)
                else:
                    for c, n in step.items():
                        self._connections.arrived(c, n)
            self._clock.then(part.clock)
            part.others = part.trades = part.claims = part.steps = None
            self._parts[name] = part
            self.reads[name] += 1
            self.stored_bytes += part.size
            yield name, part.evidence

    def verdicts(self) -> FrameVerdicts:
        """与 judge_frames 相同。重复键的后一份，其序号必不大于此前最大值：或在段内看得出，或段首序号不大于此前各段的最大值。

        后一种情形把该段内不大于该值的键都当作嫌疑，多出来的键只有一份，不影响判定。
        """
        highest, suspects, flagged = {}, set(), []
        for name, part in self._parts.items():
            limits = {s: highest[s] for s, (first, _, _) in part.streams.items() if s in highest and first <= highest[s]}
            if limits:
                flagged.append((self.reader.root, name, part.stored, limits))
                self.reads[name] += 1
            suspects |= part.suspects
            for s, (_, _, top) in part.streams.items():
                highest[s] = max(highest.get(s, top), top)
        for keys, used in self.pool.map(_keys_up_to, flagged):
            suspects |= keys
            self.stored_bytes += used
        by_stream = {}
        for key in suspects:
            by_stream.setdefault(key[:4], []).append(key)
        tasks = []
        for name, part in self._parts.items():
            keys = {k for s, (_, low, top) in part.streams.items() for k in by_stream.get(s, ()) if low <= k[4] <= top}
            if keys:
                tasks.append((self.reader.root, name, part.stored, keys))
                self.reads[name] += 1
        groups = {}
        for rows, used in self.pool.map(_collect, tasks):
            self.stored_bytes += used
            for key, row in rows:
                groups.setdefault(key, []).append(row)
        return group_verdicts(groups, self._audit)

    def survey(self, damages: list[dict]) -> tuple[list[dict], list[tuple], Setbacks]:
        """与 quality._survey 相同。"""
        ends = sorted({d["end_ns"] for d in damages if d["start_ns"] is not None})
        following = dict.fromkeys(ends, self.end)
        for name, part in self._parts.items():
            if part.times is None or not ends:
                continue
            low, high = part.times
            for e in ends[: bisect_right(ends, low - 1)]:
                following[e] = min(following[e], low)
            if inside := [e for e in ends if low <= e < high]:
                used = []
                times = [r.get("received_at_ns") or 0 for r in _again(self.reader.root, name, part.stored, part.frames, used)]
                self.reads[name] += 1
                self.stored_bytes += sum(used)
                for e in inside:
                    following[e] = min(following[e], min(t for t in times if t > e))
        windows = [(d["name"], self.start, self.end) if d["start_ns"] is None else (d["name"], d["start_ns"], following[d["end_ns"]]) for d in damages]
        return self._connections.listed(), windows, self._clock

    def replay(self, connections: list[dict], planned, spots: dict, verdicts: FrameVerdicts, start: int, end: int) -> list[_Lane]:
        """与 quality._replay 相同。各路按帧数分成进程数那么多组，每组只读含有自己连接的段。"""
        frames, members = {}, {}
        for part in self._parts.values():
            for c, n in part.frames.items():
                frames[c] = frames.get(c, 0) + n
        for c in connections:
            members.setdefault((c["id"], c["markets"]), set()).add(c["connection"])
        groups = [[0, set()] for _ in range(self.pool.jobs)]
        for lane in sorted(members.values(), key=lambda m: (-sum(frames.get(c, 0) for c in m), min(m))):
            group = min(groups, key=lambda g: g[0])
            group[0] += sum(frames.get(c, 0) for c in lane) + 1
            group[1] |= lane
        slim = FrameVerdicts(verdicts.duplicates, verdicts.conflicts, set(), verdicts.unproven, [])
        # 没有自己的连接但有连接打开的段也要读：别路的连接打开时可能取代自己
        tasks = [(self.reader.root, [(n, p.stored) for n, p in self._parts.items() if p.opens or not mine.isdisjoint(p.frames)], mine, connections, frozenset(planned), spots, slim, start, end)
                 for _, mine in groups if mine]  # fmt: skip
        self.reads.update(name for t in tasks for name, _ in t[1])
        found = {}
        for lanes, used in self.pool.map(_advance, tasks):
            found.update(lanes)
            self.stored_bytes += used
        return [found[i] for i in sorted(found)]

    def effort(self) -> dict:
        """整段读取的次数与字节数。随进程数、分组与存放形态而变，因此不进报告。

        只计对已封段的整段读取：不含建目录时的段头预读、清单、对象、损坏文件与接管记录的核对，也不是操作系统的物理磁盘读取量。
        content_bytes 按原文大小乘次数计，段的原文由段名决定，不会改变。
        """
        content = sum(n * self._parts[name].content for name, n in self.reads.items())
        return {"segments": len(self._parts), "reads": dict(sorted(Counter(self.reads.values()).items())), "stored_bytes": self.stored_bytes, "content_bytes": content}
