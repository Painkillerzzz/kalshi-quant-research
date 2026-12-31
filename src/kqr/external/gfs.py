"""GFS 批次清单：由索引文件选出所需报文的字节范围。变量含义只来自索引，报文内容不解码。"""

import re
from datetime import UTC, datetime, timedelta

from kqr.external.batches import BatchPlan, Input

CYCLE_H = 6
LINE = re.compile(r"\d+(?:\.\d+)?:(\d+):d=(\d{10}):([^:]+):([^:]+):([^:]+):.*")


class IndexInvalid(ValueError):
    """索引内容不合法，或不能唯一确定所需报文。"""


def runs(start_ns: int, end_ns: int) -> list[str]:
    """初始化时刻在 [start, end) 内的批次，形如 2030010106。"""
    at = datetime.fromtimestamp(start_ns // 10**9, UTC).replace(minute=0, second=0)
    at -= timedelta(hours=at.hour % CYCLE_H)
    out = []
    while (ns := int(at.timestamp()) * 10**9) < end_ns:
        if ns >= start_ns:
            out.append(f"{at:%Y%m%d%H}")
        at += timedelta(hours=CYCLE_H)
    return out


def run_ns(run: str) -> int:
    return int(datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=UTC).timestamp()) * 10**9


def data_path(run: str, hour: int) -> str:
    return f"/gfs.{run[:8]}/{run[8:]}/atmos/gfs.t{run[8:]}z.pgrb2.0p25.f{hour:03}"


def select(index: str, run: str, hour: int, variable: str, level: str) -> tuple[int, int]:
    """返回闭区间。起止都取自索引，末条报文没有下一条可作终点，因此不接受。"""
    rows = [LINE.fullmatch(x) for x in index.splitlines()]
    if not rows or not all(rows):
        raise IndexInvalid("索引有无法解析的行")
    offsets = [int(r[1]) for r in rows]
    if offsets != sorted(offsets) or {r[2] for r in rows} != {run}:
        raise IndexInvalid("索引乱序，或不属于该批次")
    when = "anl" if hour == 0 else f"{hour} hour fcst"
    found = [int(r[1]) for r in rows if (r[3], r[4], r[5]) == (variable, level, when)]
    if len(found) != 1 or offsets.count(found[0]) != 1:
        raise IndexInvalid(f"{variable} {level} {when} 不能唯一定位")
    following = next((o for o in offsets if o > found[0]), None)
    if following is None:
        raise IndexInvalid("所需报文是末条，无法确定终点")
    return found[0], following - 1


def horizon(hours: list[int], fields: list[tuple[str, str]]) -> str:
    return ",".join(map(str, hours)) + "|" + ";".join(f"{v}@{lev}" for v, lev in fields)


def plan(environment: str, run: str, hours: list[int], fields: list[tuple[str, str]], indexes: dict[int, str]) -> BatchPlan:
    inputs = tuple(Input(f"f{h:03}:{v}:{lev}", data_path(run, h), "grib2", select(indexes[h], run, h, v, lev)) for h in hours for v, lev in fields)
    return BatchPlan(environment, "noaa_gfs", "gfs_0p25", horizon(hours, fields), run, inputs)
