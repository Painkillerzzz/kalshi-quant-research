"""静态 HTML 与 SVG 的拼装。输出不含脚本、表单和外部资源，由 CSP 再保证一次。所有文本先转义。"""

from datetime import UTC, datetime
from hashlib import sha256
from html import escape

CSS = """
:root{color-scheme:light;--bg:#f7f7f6;--card:#fff;--ink:#191919;--ink2:#666;--line:#e4e4e2;--track:#efefef;--s1:#257de0;--s2:#f47230;--neg:#ec4647;--g1:#84b9f3;--g2:#338ced;--g3:#1757ac;
--good:#0aac23;--warning:#fbb315;--serious:#f18a59;--critical:#dc3c3d}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#303030;--track:#383838;--s1:#338ced;--s2:#e76624;--neg:#eb6263;--g1:#84b9f3;--g2:#338ced;--g3:#1b64be}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 system-ui,-apple-system,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
main,header{max-width:1180px;margin:0 auto;padding:0 20px}header{padding-top:18px}h1{font-size:20px;margin:0 0 2px}h2{font-size:15px;margin:0 0 10px}a{color:inherit;text-decoration:underline;text-decoration-color:var(--ink2);text-underline-offset:3px}
nav{display:flex;gap:18px;border-bottom:1px solid var(--line);margin-top:12px;flex-wrap:wrap}nav a{padding:8px 0;text-decoration:none;color:var(--ink2)}nav a.on{color:var(--ink);border-bottom:2px solid var(--ink)}
.note{color:var(--ink2);font-size:13px;margin:4px 0}.banner{margin:14px 0 0;padding:9px 12px;border:1px solid var(--warning);border-left-width:5px;background:var(--card);font-weight:600}
section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px;margin:16px 0}.wrap{overflow-x:auto}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin:16px 0}.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}.tile b{display:block;font-size:24px;font-weight:600;line-height:1.3}.tile span{color:var(--ink2);font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:6px 10px 6px 0;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--ink2);font-weight:500;white-space:nowrap}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}td.id{overflow-wrap:break-word}.sev{white-space:nowrap}
tr:target,article:target{outline:2px solid var(--s1);outline-offset:-2px}article{border-top:1px solid var(--line);padding:10px 0}article h3{font-size:13px;margin:0 0 4px;overflow-wrap:anywhere}
.key{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 5px 0 0}.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--ink2);font-size:13px;margin:0 0 8px}
svg{display:block;max-width:100%}svg text{fill:var(--ink2);font-size:12px}svg text.v{fill:var(--ink)}summary{cursor:default;color:var(--ink2)}
"""
PAGES = (("index", "采集完整性"), ("replay", "回放质量"), ("model", "模型校准"), ("account", "资金与异常"))
BANNERS = {
    "synthetic": "合成数据：只用于验证界面与计算，不代表任何真实行情、成交或收益。",
    "replay": "历史回放：成交为模拟估计，不是真实成交，也不是已证实的收益。",
    "paper": "纸面账户：成交为模拟估计，不是真实成交。",
    "demo": "Demo 环境：不能证明生产环境的成交率。",
}
SEVERITY = {"warning": ("注意", "▲"), "serious": ("严重", "◆"), "critical": ("危急", "■"), "good": ("正常", "●")}


def e(value) -> str:
    return escape(str(value), quote=True)


def when(ns: int | None) -> str:
    """精确到毫秒显示，纳秒原值在证据页。"""
    if ns is None:
        return "—"
    return datetime.fromtimestamp(ns // 10**9, UTC).strftime("%Y-%m-%d %H:%M:%S") + (f".{ns // 10**6 % 1000:03d}" if ns % 10**9 else "") + "Z"


def scaled(value: int, places: int, least: int = 2) -> str:
    """整数定点转文本，不经浮点，不舍入，至少保留 least 位小数。"""
    digits = str(abs(value)).rjust(places + 1, "0")
    whole, part = digits[:-places], digits[-places:].rstrip("0").ljust(least, "0")
    return f"{'−' if value < 0 else ''}{int(whole):,}" + (f".{part}" if part else "")


def usd(half: int) -> str:
    """半个 _e6 → 美元。"""
    return scaled(half * 5, 7)


def percent(ppm: int | None) -> str:
    return "—" if ppm is None else f"{ppm // 10_000}.{ppm % 10_000:04d}%"


def hours(ns: int) -> str:
    """不足 0.1 小时用秒，都向下取到千分之一；不足一格但非零时如实写出。"""
    unit, size = ("小时", 3600 * 10**6) if ns >= 360 * 10**9 else ("秒", 10**6)
    n = ns // size
    return f"<0.001 秒（{ns} 纳秒）" if ns and not n else f"{n // 1000:,}.{n % 1000:03d} {unit}"


def anchor(kind: str, key: str) -> str:
    return "r" + sha256(f"{kind}\0{key}".encode()).hexdigest()[:16]


def table(head: list, rows: list, numeric=()) -> str:
    """单元格须已是 HTML。"""
    if not rows:
        return '<p class="note">没有记录。</p>'
    mark = lambda i: ' class="n"' if i in numeric else ' class="id"'  # noqa: E731
    top = "".join(f"<th{' class=n' if i in numeric else ''}>{e(h)}</th>" for i, h in enumerate(head))
    return f'<div class="wrap"><table><thead><tr>{top}</tr></thead><tbody>' + "".join("<tr>" + "".join(f"<td{mark(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows) + "</tbody></table></div>"


def section(title: str, *body: str, note: str = "") -> str:
    return f"<section><h2>{e(title)}</h2>" + (f'<p class="note">{e(note)}</p>' if note else "") + "".join(body) + "</section>"


def legend(items: list[tuple[str, str]]) -> str:
    return '<div class="legend">' + "".join(f'<span><i class="key" style="background:var(--{c})"></i>{e(name)}</span>' for name, c in items) + "</div>"


class Book:
    """一页的指标与其证据。没有来源的指标无法创建；来源指向不存在的记录时，出页即失败。"""

    def __init__(self, page: str):
        self.page, self.metrics, self.records, self.names = page, [], {}, set()

    def record(self, kind: str, key: str, title: str, data, links=()) -> None:
        self.records[kind, key] = (title, data, list(links))

    def link(self, ref: tuple[str, str], label: str) -> str:
        return f'<a href="evidence-{self.page}.html#{anchor(*ref)}">{e(label)}</a>'

    def metric(self, name: str, value: str, formula: str, sources: list[tuple[str, str]], label: str | None = None) -> str:
        if not sources:
            raise ValueError(f"指标 {name} 没有证据来源")
        if name in self.names:
            raise ValueError(f"指标 {name} 重名")
        self.names.add(name)
        self.metrics.append((name, value, formula, list(dict.fromkeys(sources))))
        return self.link(("metric", name), label or value)

    def tile(self, name, value, formula, sources, sub="") -> str:
        return f'<div class="tile"><span>{e(name)}</span><b>{self.metric(name, value, formula, sources)}</b><span>{e(sub)}</span></div>'

    def _value(self, v) -> str:
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            keys = list(dict.fromkeys(k for x in v for k in x))
            return table(keys, [[self._value(x.get(k)) for k in keys] for x in v])
        if isinstance(v, dict):
            return table(["字段", "值"], [[e(k), self._value(x)] for k, x in v.items()])
        if isinstance(v, list):
            return e("、".join(map(str, v))) or "（空）"
        return "—" if v is None else e(v)

    def evidence(self) -> str:
        known = {*self.records, *(("metric", m[0]) for m in self.metrics)}

        def to(refs):
            for r in refs:
                if r not in known:
                    raise ValueError(f"证据 {r} 不存在")
            return "、".join(f'<a href="#{anchor(*r)}">{e(self.records[r][0] if r in self.records else r[1])}</a>' for r in refs) or "—"

        out = [f'<article id="{anchor("metric", n)}"><h3>{e(n)} = {e(v)}</h3><p class="note">{e(f)}</p><p>来源：{to(s)}</p></article>' for n, v, f, s in self.metrics]
        rows = [f'<article id="{anchor(*k)}"><h3>{e(title)}</h3>{self._value(data)}<p>证据：{to(links)}</p></article>' for k, (title, data, links) in self.records.items()]
        return section("指标的算法与来源", *out) + section("记录", *rows, note="时间为 UTC 纳秒，金额 _e6、价格 _e4、数量 _e2，均为输入原值。")


def document(page: str, title: str, environment: str | None, body: str, subtitle: str = "", market: str | None = "same") -> str:
    """market 为行情环境：空为未注明，"same" 为与 environment 相同或不适用。账户不是合成而行情是合成的，两条横幅都写。"""
    nav = "".join(f'<a href="{p}.html"{" class=on" if p == page else ""}>{t}</a>' for p, t in PAGES)
    marks = ["synthetic"] if market == "synthetic" != environment else []
    lines = [BANNERS[x] for x in (*marks, environment) if x in BANNERS] + (["行情环境未注明：不能排除输入是合成数据。"] if market is None and environment != "synthetic" else [])
    warn = "".join(f'<div class="banner">{x}</div>' for x in lines)
    return (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\">"
        f'<meta name="referrer" content="no-referrer"><title>{e(title)}</title><style>{CSS}</style></head><body><header><h1>{e(title)}</h1><p class="note">{e(subtitle)}</p><nav>{nav}</nav>{warn}</header><main>{body}</main></body></html>\n'
    )


# ---- 图 ----


def strip(spans: list[tuple[int, int, str, str]], start: int, end: int, width=560, height=14) -> str:
    """时间条。spans 为 (开始, 结束, 颜色变量, 提示)。极短的区间画成最小可见宽度，长短以表格为准。"""
    parts = [f'<rect width="{width}" height="{height}" rx="3" fill="var(--track)"/>']
    for a, b, color, tip in sorted(spans, key=lambda s: s[2] != "good"):  # 失效画在有效之上，不被盖住
        x, w = (a - start) * width / (end - start), (b - a) * width / (end - start)
        parts.append(f'<rect x="{min(x, width - 2):.2f}" width="{max(w, 2):.2f}" height="{height}" fill="var(--{color})"><title>{e(tip)}</title></rect>')
    return f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="时间条">{"".join(parts)}</svg>'


def diverging(rows: list[tuple[str, int, str]], width=860) -> str:
    """横向条，零线居中。rows 为 (名称, 数值, 显示文本)。"""
    left, right, step = 150, 120, 30
    low, high = min(0, *(v for _, v, _ in rows)), max(0, *(v for _, v, _ in rows))
    scale = (width - left - 2 * right) / ((high - low) or 1)
    zero, out = left + right - low * scale, []
    for i, (name, v, shown) in enumerate(rows):
        y, w = i * step + 6, abs(v) * scale
        x = zero if v >= 0 else zero - w
        r = min(4, w)
        path = f"M{zero:.1f},{y}H{x + w - r:.1f}q{r},0 {r},{r}V{y + 18 - r}q0,{r} -{r},{r}H{zero:.1f}Z" if v >= 0 else f"M{zero:.1f},{y}H{x + r:.1f}q-{r},0 -{r},{r}V{y + 18 - r}q0,{r} {r},{r}H{zero:.1f}Z"
        out.append(f'<text x="0" y="{y + 13}">{e(name)}</text>')
        if v:
            out.append(f'<path d="{path}" fill="var(--{"s1" if v > 0 else "neg"})"><title>{e(name)} {e(shown)}</title></path>')
        out.append(f'<text class="v" x="{(zero + w + 6) if v >= 0 else (x - 6):.1f}" y="{y + 13}" text-anchor="{"start" if v >= 0 else "end"}">{e(shown)}</text>')
    h = len(rows) * step + 4
    return f'<div class="wrap"><svg viewBox="0 0 {width} {h}" width="{width}" height="{h}" role="img" aria-label="归因">{"".join(out)}<line x1="{zero:.1f}" x2="{zero:.1f}" y1="0" y2="{h}" stroke="var(--ink2)"/></svg></div>'


def reliability(bins: list[tuple[float, float, int, str]], size=240) -> str:
    """横轴平均预测，纵轴实际频率。点的大小不编码样本数，样本数见提示与表。"""
    m, s = 34, size - 44
    x, y = (lambda v: m + v * s), (lambda v: 10 + (1 - v) * s)
    grid = "".join(f'<line x1="{m}" x2="{m + s}" y1="{y(t)}" y2="{y(t)}" stroke="var(--line)"/><text x="{m - 6}" y="{y(t) + 4}" text-anchor="end">{t:g}</text><text x="{x(t)}" y="{y(0) + 18}" text-anchor="middle">{t:g}</text>' for t in (0, 0.5, 1))
    line = " ".join(f"{x(p):.1f},{y(o):.1f}" for p, o, *_ in bins)
    dots = "".join(f'<circle cx="{x(p):.1f}" cy="{y(o):.1f}" r="4.5" fill="var(--s1)" stroke="var(--card)" stroke-width="2"><title>{e(tip)}</title></circle>' for p, o, _, tip in bins)
    return f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img" aria-label="可靠性曲线">{grid}<line x1="{x(0)}" y1="{y(0)}" x2="{x(1)}" y2="{y(1)}" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="6 4"><title>完全校准</title></line><polyline points="{line}" fill="none" stroke="var(--s1)" stroke-width="2"/>{dots}</svg>'


def equity(rows: list[tuple[int, int, int, int]], width=860, height=220) -> str:
    """rows 为 (时刻, 总现金, 权益下界, 权益上界)，_e6。阶梯线：两次记录之间不插值。"""
    left, bottom = 70, 24
    t0, t1 = rows[0][0], rows[-1][0]
    low, high = min(min(r[1:]) for r in rows), max(max(r[1:]) for r in rows)
    pad = max((high - low) // 10, 1)
    low, high = low - pad, high + pad
    x = lambda t: left + (t - t0) * (width - left - 12) / ((t1 - t0) or 1)  # noqa: E731
    y = lambda v: 8 + (high - v) * (height - bottom - 8) / (high - low)  # noqa: E731

    def steps(k):
        pts = []
        for a, b in zip(rows, [*rows[1:], None]):
            pts.append((x(a[0]), y(a[k])))
            if b:
                pts.append((x(b[0]), y(a[k])))
        return pts

    text = lambda pts: " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)  # noqa: E731
    ticks = "".join(f'<line x1="{left}" x2="{width - 12}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)"/><text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{e(scaled(v // 10_000, 2))}</text>' for v in (low + pad, (low + high) // 2, high - pad))
    dots = "".join(f'<circle cx="{x(t):.1f}" cy="{y(c):.1f}" r="4" fill="var(--s2)" stroke="var(--card)" stroke-width="2"><title>{e(when(t))} 现金 {e(scaled(c, 6))}，权益 {e(scaled(a, 6))} 至 {e(scaled(b, 6))}</title></circle>' for t, c, a, b in rows)
    return (
        legend([("权益上下界", "s1"), ("总现金", "s2")])
        + f'<div class="wrap"><svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="权益与现金">{ticks}'
        f'<polygon points="{text(steps(3) + steps(2)[::-1])}" fill="var(--s1)" fill-opacity=".18" stroke="var(--s1)" stroke-width="1.5"/>'
        f'<polyline points="{text(steps(1))}" fill="none" stroke="var(--s2)" stroke-width="2"/>{dots}'
        f'<text x="{left}" y="{height - 6}">{e(when(t0))}</text><text x="{width - 12}" y="{height - 6}" text-anchor="end">{e(when(t1))}</text></svg></div>'
    )
