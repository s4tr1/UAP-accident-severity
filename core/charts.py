import html
import json
import math

GREEN, CYAN, ORANGE, RED = "#4ade80", "#22d3ee", "#f59e0b", "#ff6b6b"
SEV_COLORS = [GREEN, CYAN, ORANGE, RED]

BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;700&display=swap');
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:transparent;color:#e6edf3;font-family:Inter,sans-serif}
.wrap{display:flex;flex-direction:column;height:100vh}
.wrap svg{flex:1;min-height:0;width:100%}
.grid{stroke:#222c3a;stroke-width:1;fill:none}
.tick,.lbl{fill:#8b98a9;font:11px 'JetBrains Mono',monospace}
.val{fill:#e6edf3;font:700 11px 'JetBrains Mono',monospace}
.bar{transform-box:fill-box;transform-origin:50% 100%;animation:grow .7s ease-out both;cursor:pointer}
.bar:hover{filter:brightness(1.25)}
.bar.dim{opacity:.55}
@keyframes grow{from{transform:scaleY(0)}to{transform:scaleY(1)}}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:8px}
.tile{border:1px solid #222c3a;border-radius:10px;padding:8px 4px;text-align:center;font-family:'JetBrains Mono',monospace;background:#0f141b}
.tile small{display:block;color:#8b98a9;font-size:11px}
.tile b{font-size:15px}
.tile.on{border-color:#4ade80;box-shadow:inset 0 0 0 1px #4ade8055}
.legend{display:flex;gap:14px;flex-wrap:wrap;font:11px 'JetBrains Mono',monospace;color:#8b98a9;margin-bottom:4px}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
"""


def _doc(body, extra_css=""):
    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<style>{BASE_CSS}{extra_css}</style></head><body>{body}</body></html>")


def _shade(color, factor):
    h = color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    if factor >= 0:
        r, g, b = (int(c + (255 - c) * factor) for c in (r, g, b))
    else:
        r, g, b = (int(c * (1 + factor)) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def _legend(items):
    dots = "".join(f"<span><i style='background:{c}'></i>{html.escape(n)}</span>" for n, c in items)
    return f"<div class='legend'>{dots}</div>"


def iso_bars(groups, labels, vmin=0.0, vmax=1.0, tick="{:.0%}", value_fmt=None, highlight=None):
    W, H, L, R, T, B = 640, 300, 46, 24, 34, 38
    pw, ph = W - L - R, H - T - B
    gw = pw / len(groups)
    base = T + ph
    out = [f"<svg viewBox='0 0 {W} {H}' preserveAspectRatio='xMidYMid meet'>"]

    for t in range(5):
        y = base - ph * t / 4
        v = vmin + (vmax - vmin) * t / 4
        out.append(f"<line class='grid' x1='{L}' x2='{W - R}' y1='{y:.1f}' y2='{y:.1f}'/>")
        out.append(f"<text class='tick' x='{L - 8}' y='{y + 4:.1f}' text-anchor='end'>{tick.format(v)}</text>")

    for gi, group in enumerate(groups):
        n = len(group)
        bw = min(46.0, gw * 0.66 / n)
        gap = 6.0 if n > 1 else 0.0
        d = bw * 0.38
        total = n * bw + (n - 1) * gap + d
        x0 = L + gi * gw + (gw - total) / 2

        for bi, (value, color, tip) in enumerate(group):
            frac = (value - vmin) / (vmax - vmin) if vmax > vmin else 0.0
            h = max(3.0, ph * min(1.0, max(0.0, frac)))
            x = x0 + bi * (bw + gap)
            top = base - h
            dim = " dim" if highlight is not None and gi != highlight else ""
            delay = (gi * n + bi) * 70

            top_face = f"{x:.1f},{top:.1f} {x + d:.1f},{top - d * 0.6:.1f} {x + bw + d:.1f},{top - d * 0.6:.1f} {x + bw:.1f},{top:.1f}"
            side_face = f"{x + bw:.1f},{top:.1f} {x + bw + d:.1f},{top - d * 0.6:.1f} {x + bw + d:.1f},{base - d * 0.6:.1f} {x + bw:.1f},{base:.1f}"

            out.append(f"<g class='bar{dim}' style='animation-delay:{delay}ms'><title>{html.escape(tip)}</title>")
            out.append(f"<polygon points='{top_face}' fill='{_shade(color, 0.35)}'/>")
            out.append(f"<polygon points='{side_face}' fill='{_shade(color, -0.35)}'/>")
            out.append(f"<rect x='{x:.1f}' y='{top:.1f}' width='{bw:.1f}' height='{h:.1f}' fill='{color}'/>")
            if value_fmt:
                out.append(f"<text class='val' x='{x + (bw + d) / 2:.1f}' y='{top - d * 0.6 - 6:.1f}' text-anchor='middle'>{value_fmt.format(value)}</text>")
            out.append("</g>")

        out.append(f"<text class='lbl' x='{L + gi * gw + gw / 2:.1f}' y='{H - 14}' text-anchor='middle'>{html.escape(labels[gi])}</text>")

    out.append("</svg>")
    return "".join(out)


def prob_chart(proba, pred):
    groups = [[(float(p), SEV_COLORS[i], f"Severity {i + 1}: {p:.2%}")] for i, p in enumerate(proba)]
    svg = iso_bars(groups, [f"S{i + 1}" for i in range(4)], 0.0, 1.0, value_fmt="{:.1%}", highlight=pred)
    tiles = "".join(
        f"<div class='tile{' on' if i == pred else ''}'><small>Sev {i + 1}</small>"
        f"<b style='color:{SEV_COLORS[i]}'>{p:.1%}</b></div>"
        for i, p in enumerate(proba)
    )
    return _doc(f"<div class='wrap'>{svg}<div class='tiles'>{tiles}</div></div>")


def compare_chart(names, series, vmin, vmax):
    groups = [
        [(vals[i], color, f"{names[i]} · {label}: {vals[i]:.4f}") for label, color, vals in series]
        for i in range(len(names))
    ]
    svg = iso_bars(groups, names, vmin, vmax, tick="{:.2f}")
    legend = _legend([(label, color) for label, color, _ in series])
    return _doc(f"<div class='wrap'>{legend}{svg}</div>")


def hbar_chart(items, color=GREEN):
    mx = max(v for _, v in items) or 1
    rows = "".join(
        f"<div style='display:grid;grid-template-columns:90px 1fr 90px;gap:10px;align-items:center;margin:6px 0;font:12px JetBrains Mono,monospace'>"
        f"<span style='color:#8b98a9'>{html.escape(n)}</span>"
        f"<div style='background:#0f141b;border:1px solid #222c3a;border-radius:6px;height:12px'>"
        f"<i style='display:block;height:100%;width:{v / mx * 100:.1f}%;background:{c};border-radius:5px'></i></div>"
        f"<b>{v:,}</b></div>"
        for (n, v), c in zip(items, SEV_COLORS)
    )
    return _doc(rows)


def radar(axes, series):
    cx, cy, R, n = 220, 185, 115, len(axes)

    def pt(i, r):
        a = -math.pi / 2 + 2 * math.pi * i / n
        return cx + r * math.cos(a), cy + r * math.sin(a)

    out = ["<svg viewBox='0 0 440 370'>"]
    for k in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, R * k) for i in range(n)))
        out.append(f"<polygon class='grid' points='{pts}'/>")
    for i, name in enumerate(axes):
        x, y = pt(i, R)
        lx, ly = pt(i, R + 20)
        anchor = "middle" if abs(lx - cx) < 8 else ("start" if lx > cx else "end")
        out.append(f"<line class='grid' x1='{cx}' y1='{cy}' x2='{x:.1f}' y2='{y:.1f}'/>")
        out.append(f"<text class='lbl' x='{lx:.1f}' y='{ly + 4:.1f}' text-anchor='{anchor}'>{html.escape(name)}</text>")
    for name, values, color in series:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, R * min(1.0, max(0.02, v))) for i, v in enumerate(values)))
        out.append(f"<polygon points='{pts}' fill='{color}' fill-opacity='0.18' stroke='{color}' stroke-width='2'><title>{html.escape(name)}</title></polygon>")
    out.append("</svg>")
    legend = _legend([(name, color) for name, _, color in series])
    return _doc(f"<div class='wrap'>{legend}{''.join(out)}</div>")


def line_chart(series):
    W, H, L, R, T, B = 640, 260, 46, 20, 16, 34
    pw, ph = W - L - R, H - T - B
    ymax = max(max(v) for _, v, _ in series)
    ymax = max(0.05, math.ceil(ymax * 20) / 20)
    n = len(series[0][1])

    def X(i):
        return L + pw * i / (n - 1)

    def Y(v):
        return T + ph - ph * v / ymax

    out = [f"<svg viewBox='0 0 {W} {H}'>"]
    for t in range(5):
        v = ymax * t / 4
        out.append(f"<line class='grid' x1='{L}' x2='{W - R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}'/>")
        out.append(f"<text class='tick' x='{L - 8}' y='{Y(v) + 4:.1f}' text-anchor='end'>{v:.0%}</text>")
    for h in range(0, n, 3):
        out.append(f"<text class='tick' x='{X(h):.1f}' y='{H - 10}' text-anchor='middle'>{h:02d}:00</text>")
    for name, values, color in series:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(values))
        out.append(f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='2.2'/>")
        for i, v in enumerate(values):
            out.append(f"<circle cx='{X(i):.1f}' cy='{Y(v):.1f}' r='3' fill='{color}'><title>{html.escape(name)} · {i:02d}:00 · {v:.1%}</title></circle>")
    out.append("</svg>")
    legend = _legend([(name, color) for name, _, color in series])
    return _doc(f"<div class='wrap'>{legend}{''.join(out)}</div>")


def ring(conf, color):
    c = 2 * math.pi * 46
    svg = (
        "<svg viewBox='0 0 120 120'>"
        "<circle cx='60' cy='60' r='46' fill='none' stroke='#222c3a' stroke-width='9'/>"
        f"<circle cx='60' cy='60' r='46' fill='none' stroke='{color}' stroke-width='9' stroke-linecap='round' "
        f"stroke-dasharray='{c * conf:.1f} {c:.1f}' transform='rotate(-90 60 60)'/>"
        f"<text class='val' x='60' y='60' text-anchor='middle' style='font-size:17px'>{conf:.1%}</text>"
        "<text class='lbl' x='60' y='77' text-anchor='middle'>CONF</text></svg>"
    )
    return _doc(f"<div class='wrap'>{svg}</div>")


def orbit(proba):
    data = json.dumps({"p": [float(x) for x in proba], "c": SEV_COLORS})
    js = """
const D=__DATA__;
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
function fit(){cv.width=cv.clientWidth*devicePixelRatio;cv.height=cv.clientHeight*devicePixelRatio}
fit();addEventListener('resize',fit);
const V=[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
const E=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
function draw(t){
  const w=cv.width,h=cv.height,s=Math.min(w,h)*0.2;
  ctx.clearRect(0,0,w,h);
  const a=t/2200,b=0.6;
  const P=V.map((v,i)=>{
    const k=0.65+1.1*D.p[i%4];
    const x=v[0]*k,y=v[1]*k,z=v[2]*k;
    const x1=x*Math.cos(a)+z*Math.sin(a),z1=-x*Math.sin(a)+z*Math.cos(a);
    const y1=y*Math.cos(b)-z1*Math.sin(b),z2=y*Math.sin(b)+z1*Math.cos(b);
    const f=3.5/(3.5+z2);
    return [w/2+x1*s*f,h/2+y1*s*f,i%4];
  });
  ctx.lineWidth=2*devicePixelRatio;
  E.forEach(([i,j])=>{
    ctx.strokeStyle=D.c[P[i][2]];
    ctx.beginPath();ctx.moveTo(P[i][0],P[i][1]);ctx.lineTo(P[j][0],P[j][1]);ctx.stroke();
  });
  P.forEach(p=>{
    ctx.fillStyle=D.c[p[2]];
    ctx.beginPath();ctx.arc(p[0],p[1],3.5*devicePixelRatio,0,7);ctx.fill();
  });
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
""".replace("__DATA__", data)
    css = "canvas{width:100%;height:100vh;display:block}"
    return _doc(f"<canvas id='cv'></canvas><script>{js}</script>", css)


SHAP_CSS = """
.hd{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font:12px 'JetBrains Mono',monospace;border:1px solid #222c3a;border-radius:8px;padding:8px 12px;margin-bottom:6px;background:#0f141b}
.row{display:grid;grid-template-columns:minmax(110px,1.15fr) 1.4fr 58px;gap:10px;align-items:center;font:12px 'JetBrains Mono',monospace;padding:5px 0}
.nm{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#c5d0dc}
.trk{position:relative;height:12px;background:#0f141b;border-radius:6px;border:1px solid #222c3a}
.trk i{position:absolute;top:0;bottom:0;border-radius:6px}
.trk u{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:#3a4657}
.row b{text-align:right}
"""


def shap_rows(items, base, out):
    mx = max([abs(v) for _, v in items] + [1e-9])
    rows = []
    for label, v in items:
        w = abs(v) / mx * 50
        color = RED if v > 0 else CYAN
        left = 50 if v > 0 else 50 - w
        rows.append(
            f"<div class='row'><span class='nm' title='{html.escape(label)}'>{html.escape(label)}</span>"
            f"<div class='trk'><i style='left:{left:.1f}%;width:{w:.1f}%;background:{color}'></i><u></u></div>"
            f"<b style='color:{color}'>{v:+.3f}</b></div>"
        )
    head = (f"<div class='hd'><span>Base E[f(x)]: <b>{base:.3f}</b></span>"
            f"<span style='color:#4ade80'>Output f(x): <b>{out:.3f}</b></span></div>")
    return _doc(head + "".join(rows), SHAP_CSS)


HM_CSS = """
.hm{width:100%;border-collapse:separate;border-spacing:4px;font:12px 'JetBrains Mono',monospace}
.hm th{color:#8b98a9;font-weight:500;padding:6px 4px;text-align:center}
.hm td{text-align:center;padding:12px 4px;border-radius:6px;color:#e6edf3}
"""


def heat_table(matrix, names):
    head = "<tr><th></th>" + "".join(f"<th>Pred {html.escape(n)}</th>" for n in names) + "</tr>"
    rows = []
    for i, row in enumerate(matrix):
        cells = ""
        for j, v in enumerate(row):
            edge = "box-shadow:inset 0 0 0 1px #4ade80;" if i == j else ""
            cells += f"<td style='background:rgba(34,211,238,{0.07 + 0.75 * v:.2f});{edge}'>{v:.2f}</td>"
        rows.append(f"<tr><th>Aktual {html.escape(names[i])}</th>{cells}</tr>")
    return _doc(f"<table class='hm'>{head}{''.join(rows)}</table>", HM_CSS)


def html_table(headers, rows, best=None):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = ""
    for i, row in enumerate(rows):
        cls = " class='best'" if best == i else ""
        cells = f"<td class='nm'>{html.escape(str(row[0]))}</td>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row[1:])
        body += f"<tr{cls}>{cells}</tr>"
    return f"<div class='scroll-x'><table class='tbl'><tr>{head}</tr>{body}</table></div>"
