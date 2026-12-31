"""同源事件的真实时刻范围。盘口模块裁窗与回放排序共用这一份实现。"""

from collections.abc import Iterable
from typing import NamedTuple


class Seen(NamedTuple):
    """一条同源事件用于定时的部分。at_ns 与 available_at_ns 至少有一个。"""

    at_ns: int | None  # 来源时间
    precision_ns: int
    available_at_ns: int | None
    effect: str | None  # book：给出盘口；invalid：自此失效；其他为空


def bounds(rows: Iterable[Seen]) -> list[tuple[int, int]]:
    """按次序逐条给出 (earliest, settled)：真实时刻落在 [earliest, settled) 内，两者都不随次序减小。

    须看到完整序列：后面的来源时间限定前面的上界，前面的失效限定后面的下界。截取之后重算会得到不同结果。
    - 来源时间早于前一条的，以次序为准顺延；
    - 没有来源时间的，紧随前一条；此前没有盘口或已失效的，取收到时刻与其后来源时间的最小值；
    - 失效之后，与次序矛盾的来源时间不能证明已经恢复，只认收到时刻：其后来源时间早于发现失效（或发现时刻未知），
      或自身来源时间连同精度仍早于失效起点。
    """
    rows = list(rows)
    later, latest = [], None
    for r in reversed(rows):  # 后一条的上界也是前一条的上界
        at, width = (r.available_at_ns, 1) if r.at_ns is None else (r.at_ns, r.precision_ns)
        latest = (at, at + width) if latest is None else (min(latest[0], at), min(latest[1], at + width))
        later.append(latest)
    out, blind, broken = [], True, None  # blind：此前没有盘口，或已失效；broken：该次失效
    for r, (known, until) in zip(rows, reversed(later), strict=True):
        floor, settled = out[-1] if out else (None, until)
        doubted = False
        if r.at_ns is None:
            earliest = known if blind else floor
            doubted = blind and broken and (broken.available_at_ns is None or known < broken.available_at_ns)
        else:
            earliest = r.at_ns
            doubted = blind and broken and r.at_ns + r.precision_ns <= floor
        if doubted and r.available_at_ns is not None:
            earliest = r.available_at_ns
        if floor is not None:
            earliest = max(earliest, floor)
        out.append((earliest, max(until, earliest + 1, settled)))
        if r.effect == "invalid":
            blind, broken = True, r
        elif r.effect == "book":
            blind = False
    return out
