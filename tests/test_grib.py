"""GRIB2 单点解码。报文全部由本文件的小编码器按标准合成，期望值由原始整数独立算出。"""

import random
import struct
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

from kqr.core.canonical import utc_ns
from kqr.external.grib import Field, GribInvalid, point, points

NX, NY = 8, 5  # 45° 全球网格：北纬 90 到南纬 90，经度 0 到 315
REF = 2500.125  # float32 可精确表示
HOUR = 3600 * 10**9
D = Decimal
X = [(37 * k * k + 11 * k) % 900 + 3 for k in range(NX * NY)]


def u(v, n):
    return v.to_bytes(n, "big")


def s(v, n):
    """符号位加绝对值。"""
    return u(abs(v) | (v < 0) << (8 * n - 1), n)


def pack(values, width):
    text = "".join(f"{v:0{width}b}" for v in values) if width else ""
    return u(int(text.ljust(-(-len(text) // 8) * 8, "0"), 2), -(-len(text) // 8)) if text else b""


def sec(number, body):
    return u(len(body) + 5, 4) + u(number, 1) + body


def message(*sections, edition=2):
    body = b"".join(sections) + b"7777"
    return b"GRIB\0\0\0" + u(edition, 1) + u(16 + len(body), 8) + body


def s1(when=(2030, 1, 1, 6, 0, 0), significance=1):
    return sec(1, u(7, 2) + u(0, 2) + b"\2\1" + u(significance, 1) + u(when[0], 2) + bytes(when[1:]) + b"\0\1")


def s3(nx=NX, ny=NY, la1=90, lo1=0, la2=-90, lo2=315, step=45, scan=0, count=None, template=0, flags=0x30):
    e6 = 10**6
    return sec(3, b"\0" + u(nx * ny if count is None else count, 4) + b"\0\0" + u(template, 2) + b"\6" + bytes(15) + u(nx, 4) + u(ny, 4) + u(0, 4) + b"\xff" * 4
               + s(la1 * e6, 4) + u(lo1 * e6, 4) + u(flags, 1) + s(la2 * e6, 4) + u(lo2 * e6, 4) + u(step * e6, 4) * 2 + u(scan, 1))


def s4(hours=24, unit=1, template=0, level=(103, 0, 2), second=255):
    return sec(4, u(0, 2) + u(template, 2) + b"\0\0\2\0\x60" + bytes(3) + u(unit, 1) + u(hours, 4) + u(level[0], 1) + s(level[1], 1) + u(level[2], 4) + u(second, 1) + bytes(5))


def s5(template, count, nbits, extra=b"", ref=REF, e=0, d=1):
    return sec(5, u(count, 4) + u(template, 2) + struct.pack(">f", ref) + s(e, 2) + s(d, 2) + u(nbits, 1) + b"\0" + extra)


def bitmap(present):
    return sec(6, b"\0" + pack([int(p) for p in present], 1))


NO_MAP = sec(6, b"\xff")


def simple(values, nbits=10, **kw):
    return s5(0, len(values), nbits, **kw), sec(7, pack(values, nbits))


def complex_(values, sizes, order=0, manage=0, octets=2, inc=1, low=1, **kw):
    """None 为一级缺测，"二级" 为二级缺测。差分只在有值的点之间进行。"""
    head = b""
    if order:
        real = [v for v in values if isinstance(v, int)]
        first = real[:order]
        diff = [real[n] - real[n - 1] if order == 1 else real[n] - 2 * real[n - 1] + real[n - 2] for n in range(order, len(real))]
        least = min(diff)
        todo = iter([0] * order + [v - least for v in diff])
        values = [next(todo) if isinstance(v, int) else v for v in values]
        head = b"".join(s(v, octets) for v in [*first, least])
    groups, at = [], 0
    for n in sizes:
        groups.append(values[at : at + n])
        at += n
    assert at == len(values)
    nbits, refs, widths, body = 12, [], [], ""
    for g in groups:
        real = [v for v in g if isinstance(v, int)]
        base, holes = min(real, default=0), len(real) < len(g)
        if holes and not real and len(set(g)) == 1:
            refs.append(2**nbits - (1 if g[0] is None else 2))
            widths.append(0)
            continue
        w = (max(real, default=0) - base + (manage if holes or manage else 0)).bit_length()
        refs.append(base)
        widths.append(w)
        body += "".join(f"{v - base if isinstance(v, int) else 2**w - (1 if v is None else 2):0{w}b}" for v in g) if w else ""
    wmin, lens = min(widths), [(n - low) // inc for n in sizes[:-1]] + [0]
    extra = b"\1" + u(manage, 1) + bytes(8) + u(len(groups), 4) + u(wmin, 1) + b"\5" + u(low, 4) + u(inc, 1) + u(sizes[-1], 4) + b"\6"
    if order:
        extra += u(order, 1) + u(octets, 1)
    data = head + pack(refs, nbits) + pack([w - wmin for w in widths], 5) + pack(lens, 6) + pack([int(b) for b in body], 1)
    return s5(3 if order else 2, len(values), nbits, extra, **kw), sec(7, data)


def build(packed, grid=None, product=None, bits=NO_MAP, head=None):
    return message(head or s1(), grid or s3(), product or s4(), packed[0], bits, packed[1])


def physical(x, ref=REF, e=0, d=1):
    return (Fraction(ref) + x * Fraction(2) ** e) / Fraction(10) ** d


NODES = [(D(90 - 45 * j), D(45 * i)) for j in range(NY) for i in range(NX)]
SIZES = [1, 7, 3, 12, 2, 9, 6]
PACKED = {"5.0": simple(X), "5.2": complex_(X, SIZES), "5.3-1": complex_(X, SIZES, 1), "5.3-2": complex_(X, SIZES, 2)}


@pytest.mark.parametrize("name", PACKED)
def test_every_node(name):
    got = points(build(PACKED[name]), NODES)
    assert [Fraction(v) for _, v, _ in got] == [physical(x) for x in X]
    assert [at for _, _, at in got] == NODES
    assert point(build(PACKED[name]), *NODES[13]) == got[13]


def test_metadata():
    field = point(build(PACKED["5.0"]), D(0), D(0))[0]
    assert field == Field(0, 0, 0, 103, D(2), utc_ns("2030-01-01T06:00:00Z"), 24 * HOUR, NX, NY)
    deep = point(build(PACKED["5.0"], product=s4(90, 0, level=(106, 1, 5))), D(0), D(0))[0]
    assert deep == replace(field, level_type=106, level_value=D("0.5"), forecast_ns=90 * HOUR // 60)
    local = message(s1(), sec(2, b"local"), s3(), s4(), PACKED["5.0"][0], NO_MAP, PACKED["5.0"][1])
    assert point(local, D(0), D(0))[0] == field


@pytest.mark.parametrize("ref,e,d", [(REF, 0, 2), (0.1, -3, 1), (-271.3, 4, -2), (1e-30, -20, 0), (0.0, 0, 0)])
def test_exact_value(ref, e, d):
    ref = struct.unpack(">f", struct.pack(">f", ref))[0]
    with localcontext() as ctx:
        ctx.prec = 3  # 结果不受调用方精度影响
        got = point(build(simple(X, ref=ref, e=e, d=d)), *NODES[9])[1]
    assert Fraction(got) == physical(X[9], ref, e, d)


@pytest.mark.parametrize("scan", range(0, 256, 16))
def test_scan_modes(scan):
    west, north = bool(scan & 0x80), not scan & 0x40
    order = []
    for outer in range(NX if scan & 0x20 else NY):
        inner = range(NY if scan & 0x20 else NX)
        for n in reversed(inner) if scan & 0x10 and outer % 2 else inner:
            i, j = (outer, n) if scan & 0x20 else (n, outer)
            order.append((D(90 - 45 * j if north else 45 * j - 90), D(45 * (NX - 1 - i) if west else 45 * i)))
    lat, lon = (90, -90) if north else (-90, 90), (315, 0) if west else (0, 315)
    grid = s3(la1=lat[0], la2=lat[1], lo1=lon[0], lo2=lon[1], scan=scan)
    assert [Fraction(v) for _, v, _ in points(build(PACKED["5.3-2"], grid), order)] == [physical(x) for x in X]


@pytest.mark.parametrize("lat,lon,node", [
    ("40.7", "-73.9", (45, 270)), ("0", "-180", (0, 180)), ("0", "360", (0, 0)), ("0", "359", (0, 0)), ("0", "-22", (0, 0)),
    ("22.5", "22.5", (0, 0)), ("-22.5", "337.5", (-45, 315)), ("22.500001", "22.500001", (45, 45)), ("90", "337.500001", (90, 0)),
])
def test_nearest(lat, lon, node):
    """等距时取偏南、偏西的格点；经度跨 0 度环绕。"""
    _, value, at = point(build(PACKED["5.0"]), D(lat), D(lon))
    assert at == node and Fraction(value) == physical(X[NODES.index(node)])


@pytest.mark.parametrize("lat,lon", [("90.1", "0"), ("0", "360.1"), ("0", "-180.1"), ("NaN", "0"), ("0", "Infinity")])
def test_bad_target(lat, lon):
    with pytest.raises(GribInvalid):
        point(build(PACKED["5.0"]), D(lat), D(lon))


def test_regional_grid():
    """跨 0 度的区域网格：半格以外不外推。"""
    data = build(simple(X[:6]), s3(3, 2, 10, 350, 0, 10, 10))
    assert [at for _, _, at in points(data, [(D(9), D(-9)), (D(-4), D(14)), (D(2), D(1))])] == [(10, 350), (0, 10), (0, 0)]
    for lat, lon in ((16, 0), (-6, 0), (0, 16), (0, 344), (0, 180)):
        with pytest.raises(GribInvalid):
            point(data, D(lat), D(lon))


@pytest.mark.parametrize("name", ["5.0", "5.2", "5.3-1", "5.3-2"])
def test_bitmap(name):
    present = [k % 3 != 1 for k in range(NX * NY)]
    kept = [x for x, p in zip(X, present, strict=True) if p]
    sizes = [5, 1, len(kept) - 6]
    packed = {"5.0": simple(kept), "5.2": complex_(kept, sizes), "5.3-1": complex_(kept, sizes, 1), "5.3-2": complex_(kept, sizes, 2)}[name]
    data = build(packed, bits=bitmap(present))
    for node, x, p in zip(NODES, X, present, strict=True):
        if p:
            assert Fraction(point(data, *node)[1]) == physical(x)
        else:
            with pytest.raises(GribInvalid):
                point(data, *node)


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("manage", [1, 2])
def test_missing_values(order, manage):
    """缺测分三种：组内个别点、整组（组宽为零）、开头的点（差分初值落在其后）。"""
    values = list(X)
    for k in (0, 2, 9, *range(11, 23), 30):
        values[k] = None
    if manage == 2:
        values[5] = values[31] = "二级"
    data = build(complex_(values, SIZES, order, manage))
    for node, x in zip(NODES, values, strict=True):
        if isinstance(x, int):
            assert Fraction(point(data, *node)[1]) == physical(x)
        else:
            with pytest.raises(GribInvalid):
                point(data, *node)


def test_group_parameters():
    """组长有基准与倍数、负的初值与最小差分、组宽为零、三字节附加值。"""
    ramp = [500 - 9 * k for k in range(NX * NY)]
    for order in (1, 2):
        assert Fraction(point(build(complex_(ramp, [4, 10, 7, 16, 3], order, inc=3, low=4, octets=3)), *NODES[39])[1]) == physical(ramp[39])


OK = PACKED["5.3-2"]


def patched(at, value, packed=OK, section=0):
    """改动第 5 或第 7 节中从 1 起数的某个字节。"""
    parts = list(packed)
    parts[section] = parts[section][: at - 1] + bytes([value]) + parts[section][at:]
    return build(tuple(parts))


def short(number, size):
    """把第 number 节截到 size 字节，节长与总长同步改正，其余各节照旧。"""
    parts = {1: s1(), 3: s3(), 4: s4(), 5: OK[0], 6: NO_MAP, 7: OK[1]}
    return message(*(sec(k, p[5:size]) if k == number else p for k, p in parts.items()))


BAD = {
    "空": b"",
    "第一版": message(s1(), s3(), s4(), OK[0], NO_MAP, OK[1], edition=1),
    "两条报文": build(OK) * 2,
    "尾部多字节": build(OK) + b"\0",
    "一条报文两个场": message(s1(), s3(), s4(), OK[0], NO_MAP, OK[1], s4(), OK[0], NO_MAP, OK[1]),
    "缺节": message(s1(), s3(), s4(), OK[0], OK[1]),
    "节长为零": message(s1(), bytes(4) + b"\3"),
    "节长越界": message(s1(), b"\xff\xff\xff\xff\3"),
    "日期": build(OK, head=s1((2030, 2, 30, 0, 0, 0))),
    "时间含义": build(OK, head=s1(significance=2)),
    "网格模板": build(OK, s3(template=30)),
    "点数不符": build(OK, s3(count=39)),
    "超大网格": build(OK, s3(nx=60000, ny=60000)),
    "末点不符": build(OK, s3(lo2=300)),
    "缺格距": build(OK, s3(flags=0)),
    "扫描保留位": build(OK, s3(scan=8)),
    "产品模板": build(OK, product=s4(template=8)),
    "时间单位": build(OK, product=s4(unit=3)),
    "负预报时长": build(OK, product=s4(2**31 + 1)),
    "层状": build(OK, product=s4(second=103)),
    "数据模板": patched(11, 40),
    "参考值非有限": build(simple(X, ref=float("inf"))),
    "换算指数过大": build(simple(X, e=3000)),
    "常数场含义不定": build((s5(0, 40, 0, d=1), sec(7, b""))),
    "数据短一字节": build((PACKED["5.0"][0], sec(7, pack(X, 10)[:-1]))),
    "数据多一字节": build((OK[0], sec(7, OK[1][5:] + b"\0"))),
    "分组方式": patched(22, 0),
    "缺测方式": patched(23, 3),
    "组数过多": patched(32, 255),
    "组数为零": build((OK[0][:31] + bytes(4) + OK[0][35:], OK[1])),
    "组宽过大": patched(36, 200),
    "组长合计": patched(46, 7),
    "差分阶数": patched(48, 3),
    "附加值字节数": patched(49, 0),
    "位图沿用": build(OK, bits=sec(6, b"\xfe")),
    "位图长度": build(OK, bits=sec(6, b"\0" + bytes(4))),
    "位图计数": build(OK, bits=bitmap([1] * 39 + [0])),
}


@pytest.mark.parametrize("name", BAD)
def test_rejected(name):
    with pytest.raises(GribInvalid):
        point(BAD[name], D(0), D(0))


@pytest.mark.parametrize("number", [1, 3, 4, 5, 6, 7])
def test_a_short_section_in_an_otherwise_consistent_message_is_refused(number):
    whole = {1: 21, 3: 72, 4: 34, 5: 21, 6: 6, 7: len(OK[1])}[number]
    for size in range(5, whole):
        with pytest.raises(GribInvalid):
            point(short(number, size), D(0), D(0))


def test_constant_field():
    data = build((s5(0, 40, 0, d=0), sec(7, b"")))
    assert point(data, D(0), D(0))[1] == D("2500.125")


def test_corruption_only_raises_grib_invalid():
    """截断必拒；改字节可能仍合法，但不得抛出别的异常。"""
    rnd = random.Random(7)
    holes = [None if k % 7 == 3 else x for k, x in enumerate(X)]
    samples = [build(p) for p in PACKED.values()] + [build(complex_(holes, SIZES, 2, 2)), build(PACKED["5.3-1"], bits=bitmap([1] * 40))]
    for data in samples:
        for n in range(len(data)):
            with pytest.raises(GribInvalid):
                point(data[:n], D(10), D(10))
        for _ in range(3000):
            bad = bytearray(data)
            for _ in range(rnd.choice((1, 1, 2, 5))):
                bad[rnd.randrange(len(bad))] = rnd.choice((0, 1, 127, 128, 255, rnd.randrange(256)))
            try:
                point(bytes(bad), D(10), D(10))
            except GribInvalid:
                pass
