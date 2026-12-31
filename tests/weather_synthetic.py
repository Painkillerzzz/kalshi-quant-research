"""已知答案的合成天气：预报误差的偏差随季节变化，标签偶尔与观测不一致。可直接运行，打印各决策时刻的得分。"""

import math
import random
import sys
from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kqr.models.weather_high import buckets as bk
from kqr.models.weather_high import inputs as inp
from kqr.models.weather_high import model as mdl
from kqr.models.weather_high.day import STATIONS, climate_day

H = 3600 * 10**9
SLOTS = (-3, 9, 15)  # 相对气候日开始的小时数
NY = STATIONS["KNYC"]
SD, DRIFT, MISMATCH = 2.0, 3.0, 0.02
PARAMS = mdl.Params(window_days=365, shrink=20, prior_sd_f=5.0, min_samples=30, regimes=("SYN",))
FIRST = date(2030, 1, 1)


def bias(day):
    return 3.0 * math.cos(2 * math.pi * (day.timetuple().tm_yday - 15) / 365)


def shape(hour):
    """日变化，14 时最高，取值 -1 至 0。"""
    return (math.cos(2 * math.pi * (hour - 14) / 24) - 1) / 2


def world(day, rng):
    start, end = climate_day(NY, day)
    high = 55 - 25 * math.cos(2 * math.pi * day.timetuple().tm_yday / 365) + rng.gauss(0, 7)
    peak_error, drift = bias(day) + rng.gauss(0, SD), rng.gauss(0, DRIFT)

    def error(t):
        """误差在一天中缓慢变化，14 时恰为 peak_error。"""
        return peak_error + drift * ((t - start) / H - 14) / 24

    def predicted(t):
        return high + 18 * shape((t - start) / H)

    init = start - 5 * H
    run = inp.Run(day.isoformat(), init, init + 2 * H, "V1", tuple((init + h * H, predicted(init + h * H)) for h in range(0, 49, 3)), day.isoformat())
    seen = []
    for i in range(24):
        t = start + i * H + H // 2
        f = round(predicted(t) + error(t))
        seen.append(inp.Obs(t, f"{(f - 32) * 5 / 9:.1f}", t + H // 10, "V1", str(t)))
    top = round(max(predicted(t) + error(t) for t in range(start, end, H // 4)))
    final = top + (rng.choice((-1, 1)) if rng.random() < MISMATCH else 0)
    return run, seen, mdl.Label(day, str(final), False, end + 10 * H, "SYN", "V1", day.isoformat()), high


def ladder(centre):
    c = 2 * round(centre / 2)
    rows = [("low", "less", None, str(c - 4))] + [(f"b{i}", "between", str(c - 4 + 2 * i), str(c - 3 + 2 * i)) for i in range(4)]
    return bk.partition([bk.bucket(*r) for r in [*rows, ("high", "greater", str(c + 3), None)]])


def truth(day, high, buckets):
    """开始前的最优概率：知道真实偏差与方差。日内没有闭式解，不给出。"""
    d = NormalDist(high + bias(day), SD)

    def cdf(k):
        clean = [d.cdf(k + 0.5 + s) for s in (0, 1, -1)]
        return (1 - MISMATCH) * clean[0] + MISMATCH / 2 * (clean[1] + clean[2])

    return [(1.0 if b.hi is None else cdf(b.hi)) - (0.0 if b.lo is None else cdf(b.lo - 1)) for b in buckets]


def evaluate(days, seed, warmup=400):
    rng = random.Random(seed)
    samples, outcomes = {s: [] for s in SLOTS}, []
    loss = {s: {"oracle": [], "empirical": [], "rolling": [], "nowcast": []} for s in SLOTS}
    bins = {s: {} for s in SLOTS}
    for i in range(days):
        day = FIRST + timedelta(days=i)
        run, seen, label, high = world(day, rng)
        start, _ = climate_day(NY, day)
        table = ladder(high)
        hit = next(j for j, b in enumerate(table) if (b.lo is None or int(label.value) >= b.lo) and (b.hi is None or int(label.value) <= b.hi))
        for s in SLOTS:
            f = mdl.features(NY, day, "SYN", start + s * H, [run], seen)
            assert not isinstance(f, mdl.Absent), f
            if i >= warmup:
                loss[s]["oracle"].append(-math.log(truth(day, high, table)[hit]))
                for kind in (mdl.EMPIRICAL, mdl.ROLLING, mdl.NOWCAST):
                    p = mdl.predict(kind, PARAMS, f, table, samples[s], outcomes)
                    loss[s][kind].append(-math.log(p.buckets[hit].p))
                    if kind == mdl.NOWCAST:
                        for j, b in enumerate(p.buckets):
                            n, sp, sy = bins[s].get(int(b.p * 10), (0, 0.0, 0))
                            bins[s][int(b.p * 10)] = (n + 1, sp + b.p, sy + (j == hit))
            samples[s].append(mdl.sample(f, seen, label))
        outcomes.append(mdl.outcome(NY, label, seen))
    return {
        s: {k: sum(v) / len(v) for k, v in loss[s].items()} | {"reliability": [(b / 10, (b + 1) / 10, sp / n, sy / n, n) for b, (n, sp, sy) in sorted(bins[s].items())]}
        for s in SLOTS
    }


if __name__ == "__main__":
    for slot, r in evaluate(760, 7).items():
        print(f"决策 {slot:+d} 时  对数损失: 开始前最优 {r['oracle']:.3f}  经验基准 {r['empirical']:.3f}  滚动估计 {r['rolling']:.3f}  加当前误差 {r['nowcast']:.3f}")
        for lo, hi, p, y, n in r["reliability"]:
            print(f"    {lo:.1f}-{hi:.1f}  预测 {p:.3f}  实际 {y:.3f}  n={n}")
