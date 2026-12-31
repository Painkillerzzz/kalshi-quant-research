"""GRIB2 单条报文取点。只认规则经纬度网格 3.0、瞬时预报 4.0、打包方式 5.0 / 5.2 / 5.3，其余一律拒绝。

值 = (R + X·2^E) / 10^D。R 是 float32，X 是整数，因此值必为有限小数；全程用整数与有理数计算，返回精确的 Decimal，不舍入，也不受调用方精度设置影响。
最近格点按纬度、经度分别取最近的行与列；等距时取偏南、偏西者。目标在网格外超过半格时拒绝，不外推。
报文没有校验和：数据区被改动但长度自洽时，本模块发现不了。
"""

import struct
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
from itertools import accumulate
from math import ceil

MAX_POINTS = 1 << 21  # 0.25° 全球场约 104 万点；组宽可为零，点数必须先设上限再分配内存
MAX_BITS = 32
MAX_EXPONENT = 127
CIRCLE = 360 * 10**6  # 网格坐标单位为百万分之一度
UNIT_S = {0: 60, 1: 3600, 2: 86400, 10: 3 * 3600, 11: 6 * 3600, 12: 12 * 3600, 13: 1}
LENGTHS = {0: 21, 2: 47, 3: 49}


class GribInvalid(ValueError):
    """报文不合法、不在支持范围内，或目标点没有值。"""


@dataclass(frozen=True)
class Field:
    discipline: int
    category: int
    number: int
    level_type: int
    level_value: Decimal
    reference_time_ns: int
    forecast_ns: int
    nx: int
    ny: int


@dataclass(frozen=True)
class Grid:
    nx: int
    ny: int
    west: int
    south: int
    dx: int
    dy: int
    scan: int

    def nearest(self, lat: Decimal, lon: Decimal) -> tuple[int, tuple[Decimal, Decimal]]:
        """返回该格点在数据中的序号与经纬度，经度在 [0, 360)。"""
        need(lat.is_finite() and lon.is_finite() and -90 <= lat <= 90 and -180 <= lon <= 360, "目标经纬度越界")
        half = Fraction(1, 2)
        b = ceil((Fraction(lat) * 10**6 - self.south) / self.dy - half)
        east = (Fraction(lon) * 10**6 - self.west) % CIRCLE
        a = ceil(east / self.dx - half)
        if a >= self.nx:  # 也可能在西边界以西不足半格处
            a = ceil((east - CIRCLE) / self.dx - half)
        need(0 <= a < self.nx and 0 <= b < self.ny, "目标不在网格内")
        i = self.nx - 1 - a if self.scan & 0x80 else a
        j = b if self.scan & 0x40 else self.ny - 1 - b
        outer, inner, size = (i, j, self.ny) if self.scan & 0x20 else (j, i, self.nx)
        if self.scan & 0x10 and outer % 2:  # 相邻行反向
            inner = size - 1 - inner
        return outer * size + inner, (exact(self.south + b * self.dy, -6), exact((self.west + a * self.dx) % CIRCLE, -6))


def need(ok: bool, why: str) -> None:
    if not ok:
        raise GribInvalid(why)


def exact(n: int, exponent: int) -> Decimal:
    return Decimal(f"{n}E{exponent}")  # 由文本构造不舍入


def uint(b: bytes, octet: int, n: int) -> int:
    """octet 与标准一致，从 1 起数。"""
    return int.from_bytes(b[octet - 1 : octet - 1 + n])


def sint(b: bytes, octet: int, n: int) -> int:
    """最高位为符号，其余为绝对值，不是补码。"""
    v, top = uint(b, octet, n), 1 << (8 * n - 1)
    return top - v if v & top else v


def sections(data: bytes) -> dict[int, bytes]:
    need(len(data) >= 20 and data[:4] == b"GRIB" and data[7] == 2, "不是第 2 版 GRIB 报文")
    need(uint(data, 9, 8) == len(data) and data[-4:] == b"7777", "总长不符、被截断，或不止一条报文")
    out, at, end = {}, 16, len(data) - 4
    while at < end:
        size = uint(data[at : at + 4], 1, 4)
        need(at + 5 <= end and 5 <= size <= end - at, "节长越界")
        need(data[at + 4] > max(out, default=0), "节乱序，或一条报文含多个场")
        out[data[at + 4]] = data[at : at + size]
        at += size
    need(out.keys() - {2} == {1, 3, 4, 5, 6, 7}, "缺节或有未知节")
    return out


def read_grid(b: bytes) -> Grid:
    need(len(b) == 72 and b[5] == 0 and b[10:14] == bytes(4), "不是规则经纬度网格 3.0")
    nx, ny, scan = uint(b, 31, 4), uint(b, 35, 4), b[71]
    need(nx > 0 and ny > 0 and nx * ny == uint(b, 7, 4) <= MAX_POINTS, "网格点数不符或过大")
    need(uint(b, 39, 4) == 0 and uint(b, 43, 4) in (0, 0xFFFFFFFF), "不支持自定义角度单位")
    need(b[54] & 0x30 == 0x30 and scan & 0x0F == 0, "未给出格距，或扫描方式不支持")
    la1, lo1, la2, lo2, dx, dy = (sint(b, o, 4) for o in (47, 51, 56, 60, 64, 68))
    need(dx > 0 and dy > 0 and nx * dx <= CIRCLE, "格距不合法")
    south, north = (la1, la2) if scan & 0x40 else (la2, la1)
    west, east = (lo2, lo1) if scan & 0x80 else (lo1, lo2)
    need(-90 * 10**6 <= south and north <= 90 * 10**6 and north - south == (ny - 1) * dy, "纬度范围与格距不符")
    need((east - west - (nx - 1) * dx) % CIRCLE == 0, "经度范围与格距不符")
    return Grid(nx, ny, west, south, dx, dy, scan)


def read_field(discipline: int, ids: bytes, b: bytes, grid: Grid) -> Field:
    need(len(ids) >= 21 and ids[11] in (0, 1), "参考时刻不是分析或预报起点")
    try:
        when = datetime(uint(ids, 13, 2), *ids[14:19], tzinfo=UTC)
    except ValueError as e:
        raise GribInvalid("参考时刻不合法") from e
    need(len(b) == 34 and b[5:9] == bytes(4), "不是瞬时预报 4.0")
    ahead = sint(b, 19, 4)
    need(b[17] in UNIT_S and ahead >= 0, "预报时长不支持")
    need(b[22] != 255 and b[23] != 255 and uint(b, 25, 4) != 0xFFFFFFFF and b[28] == 255, "层次缺失，或不是单一层面")
    level = exact(sint(b, 25, 4), -sint(b, 24, 1))
    return Field(discipline, b[9], b[10], b[22], level, int(when.timestamp()) * 10**9, ahead * UNIT_S[b[17]] * 10**9, grid.nx, grid.ny)


class Bits:
    """顺序读取定宽整数。每次最多 64 个，避免在超长整数上反复移位。"""

    def __init__(self, data: bytes) -> None:
        self.data, self.at, self.end = data, 0, 8 * len(data)

    def take(self, n: int, width: int) -> list[int]:
        need(width <= MAX_BITS and n * width <= self.end - self.at, "数据长度不足或位宽过大")
        if width == 0:
            return [0] * n
        out, mask = [], (1 << width) - 1
        while n > 0:
            k = min(n, 64)
            stop = self.at + k * width
            last = (stop + 7) // 8
            chunk = int.from_bytes(self.data[self.at // 8 : last]) >> (8 * last - stop)
            out += [chunk >> shift & mask for shift in range((k - 1) * width, -1, -width)]
            self.at, n = stop, n - k
        return out

    def align(self) -> None:
        self.at = (self.at + 7) // 8 * 8


def integers(b: bytes, data: bytes) -> list[int | None]:
    """还原全部 X，缺测为 None。"""
    template = uint(b, 10, 2)
    need(LENGTHS.get(template) == len(b), "不支持的数据表示模板，或其长度不符")
    count, width = uint(b, 6, 4), b[19]
    need(0 < count <= MAX_POINTS, "数据点数不合法")
    bits = Bits(data)
    if template == 0:
        # 常数场在 D 不为零时，各家编码器对 R 是否已除以 10^D 做法不一
        need(width > 0 or sint(b, 18, 2) == 0, "常数场的含义不确定")
        out = bits.take(count, width)
    else:
        out = grouped(b, bits, count, width)
    need((bits.at + 7) // 8 == len(data), "数据节长度不符")
    return out


def grouped(b: bytes, bits: Bits, count: int, width: int) -> list[int | None]:
    manage, groups, order, octets = b[22], uint(b, 32, 4), 0, 0
    need(b[21] == 1 and manage <= 2 and 0 < groups <= count, "分组参数不支持")
    head = []
    if len(b) == LENGTHS[3]:
        order, octets = b[47], b[48]
        need(order in (1, 2) and 1 <= octets <= 4, "空间差分参数不支持")
        head = [sint(u.to_bytes(octets), 1, octets) for u in bits.take(order + 1, 8 * octets)]
    refs = bits.take(groups, width)
    bits.align()
    widths = [b[35] + w for w in bits.take(groups, b[36])]
    bits.align()
    lengths = [uint(b, 38, 4) + b[41] * n for n in bits.take(groups, b[46])]
    lengths[-1] = uint(b, 43, 4)
    bits.align()
    need(sum(lengths) == count, "各组长度之和不等于点数")
    out: list[int | None] = []
    for ref, w, n in zip(refs, widths, lengths, strict=True):
        if manage:
            # 缺测是该组位宽下的最大值（方式二另加次大值）；组宽为零时由组参考值表示整组缺测
            need(w or width, "无法区分零值与缺测")
            lowest = (1 << (w or width)) - manage
            out += [None if x >= lowest else ref + x for x in bits.take(n, w)] if w else [None if ref >= lowest else ref] * n
        elif w:
            out += [ref + x for x in bits.take(n, w)]
        else:
            out += [ref] * n
    return integrate(out, head) if order else out


def integrate(out: list[int | None], head: list[int]) -> list[int | None]:
    """还原空间差分。head 为前一或两个原值与最小差分；缺测点不参与差分。"""
    *first, least = head
    holes = None in out
    real = [x for x in out if x is not None] if holes else out
    need(len(real) >= len(first), "有值的点少于差分阶数")
    steps = [x + least for x in real[len(first) :]]
    if len(first) == 2:
        steps = accumulate(steps, initial=first[1] - first[0])
    real = accumulate(steps, initial=first[0])
    return [None if x is None else next(real) for x in out] if holes else list(real)


def locate(b: bytes, total: int, packed: int, wanted: list[int]) -> list[int]:
    """把网格序号换成数据序号。位图中为 0 的点没有数据。"""
    if b[5:] == b"\xff":
        need(packed == total, "数据点数与网格不符")
        return wanted
    need(len(b) == 6 + (total + 7) // 8 and b[5] == 0, "位图不支持或长度不符")
    bits = int.from_bytes(b[6:]) >> -total % 8
    need(bits.bit_count() == packed, "位图与数据点数不符")
    need(all(bits >> (total - 1 - k) & 1 for k in wanted), "目标点缺测")
    return [(bits >> (total - k)).bit_count() for k in wanted]


def points(data: bytes, targets: Iterable[tuple[Decimal, Decimal]]) -> list[tuple[Field, Decimal, tuple[Decimal, Decimal]]]:
    """一次解码取多点，顺序与输入相同。任一点无值则整体拒绝。"""
    part = sections(data)
    grid, b = read_grid(part[3]), part[5]
    field = read_field(data[6], part[1], part[4], grid)
    near = [grid.nearest(lat, lon) for lat, lon in targets]
    values = integers(b, part[7][5:])
    where = locate(part[6], grid.nx * grid.ny, len(values), [k for k, _ in near])
    ref = struct.unpack(">f", b[11:15])[0]
    e, d = sint(b, 16, 2), sint(b, 18, 2)
    need(abs(ref) < float("inf") and abs(e) <= MAX_EXPONENT and abs(d) <= MAX_EXPONENT, "换算参数不合法")
    out = []
    for k, (_, at) in zip(where, near, strict=True):
        x = values[k]
        need(x is not None, "目标点缺测")
        v = Fraction(ref) + x * Fraction(2) ** e
        twos = v.denominator.bit_length() - 1  # 分母是 2 的幂，乘以 5 的同次幂即化为十进制
        out.append((field, exact(v.numerator * 5**twos, -twos - d), at))
    return out


def point(data: bytes, lat: Decimal, lon: Decimal) -> tuple[Field, Decimal, tuple[Decimal, Decimal]]:
    """返回元数据、最近格点的值（原始单位）与该格点经纬度。"""
    return points(data, [(lat, lon)])[0]
