"""Inline SVG figures for the report: grouped bar charts and the architecture diagram. No chart library.

Series colours are the validated default categorical slots 1-3 (blue, orange, aqua; light-surface steps),
the same order and hues the UI uses, so a method keeps its colour everywhere."""
import html
import math
from statistics import median

COLORS = {"text": "#257de0", "image": "#f47230", "mix": "#00b894"}
LABELS = {"text": "Text RAG", "image": "Image RAG", "mix": "Mixed RAG"}
INK, MUTED, GRID = "#1d2330", "#5a6478", "#e6e8ec"
FONT = "font-family=\"'Segoe UI','Noto Sans TC',Helvetica,Arial,sans-serif\""


def _esc(s) -> str:
    return html.escape(str(s))


def _nice_step(raw: float) -> float:
    exp = 10 ** math.floor(math.log10(raw))
    return next(m * exp for m in (1, 2, 2.5, 5, 10) if m * exp >= raw)


def _bar_path(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    """A bar with rounded top corners only (the data end); the baseline end stays square."""
    r = max(0.0, min(r, w / 2, h))
    return (f"M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z")


def bar_chart(groups: list[str], series: dict[str, list[float | None]], *, y_label: str,
              y_max: float | None = None, fmt: str = "{:.2f}", width: int = 640, height: int = 280) -> str:
    left, right, top, bottom = 56, 16, 16, 64
    pw, ph = width - left - right, height - top - bottom
    values = [v for vs in series.values() for v in vs if v is not None]
    if y_max:
        step = y_max / 4
    else:  # round tick step (1, 2, 2.5 or 5 x 10^n) and an axis that ends on a tick
        top_value = max(values) if values and max(values) > 0 else 1.0
        step = _nice_step(top_value / 4)
        y_max = step * math.ceil(top_value / step)
    n_ticks = round(y_max / step)
    band = pw / len(groups)
    bar_w = min(28.0, (band * 0.7 - 2 * (len(series) - 1)) / len(series))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'role="img" {FONT} font-size="12"><title>{_esc(y_label)} by {"group" if len(groups) > 1 else "method"}'
           f'</title>']
    for i in range(n_ticks + 1):  # recessive grid and y ticks
        v = step * i
        y = top + ph - ph * v / y_max
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>'
                   f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" fill="{MUTED}">{fmt.format(v)}</text>')
    out.append(f'<text transform="translate(14,{top + ph / 2:.1f}) rotate(-90)" text-anchor="middle" '
               f'fill="{MUTED}">{_esc(y_label)}</text>')
    for gi, group in enumerate(groups):
        x0 = left + gi * band + (band - (len(series) * bar_w + 2 * (len(series) - 1))) / 2
        for si, (name, vals) in enumerate(series.items()):
            x, v = x0 + si * (bar_w + 2), vals[gi]
            if v is None:
                out.append(f'<text x="{x + bar_w / 2:.1f}" y="{top + ph - 4:.1f}" text-anchor="middle" '
                           f'font-size="10" fill="{MUTED}">n/a</text>')
                continue
            h = ph * min(v, y_max) / y_max
            if v == 0:  # a zero has no visible bar; say so, or it reads as missing data
                out.append(f'<text class="zero" x="{x + bar_w / 2:.1f}" y="{top + ph - 4:.1f}" text-anchor="middle" '
                           f'font-size="10" fill="{MUTED}">0</text>')
                continue
            out.append(f'<path class="bar" d="{_bar_path(x, top + ph - h, bar_w, h)}" fill="{COLORS.get(name, MUTED)}">'
                       f'<title>{_esc(LABELS.get(name, name))} · {_esc(group)}: {fmt.format(v)}</title></path>')
        out.append(f'<text x="{left + gi * band + band / 2:.1f}" y="{top + ph + 16:.1f}" text-anchor="middle" '
                   f'fill="{INK}">{_esc(group)}</text>')
    out.append(f'<line x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}" stroke="{MUTED}"/>')
    lx = left
    for name in series:  # legend, below the plot
        out.append(f'<rect class="swatch" x="{lx}" y="{height - 22}" width="12" height="12" rx="2" '
                   f'fill="{COLORS.get(name, MUTED)}"/><text x="{lx + 18}" y="{height - 12}" fill="{INK}">'
                   f'{_esc(LABELS.get(name, name))}</text>')
        lx += 110
    out.append("</svg>")
    return "".join(out)


# --- v4 charts: trade-offs, curves, stacks, heat map -------------------------------------------------------------
BLUES = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
         "#1b64be", "#1757ac", "#0f4a96"]  # sequential steps 100-650 of the validated palette
BUCKET_COLORS = {"rank 1": "#0f4a96", "ranks 2-5": "#257de0", "not in top 5": "#84b9f3"}  # ordinal, validated
STEP_COLORS = dict(zip(("caption", "embed_query", "retrieve", "rerank", "generate"),
                       ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96")))  # ordinal, validated on light
OFFLINE_COLORS = dict(zip(("rendering", "text extraction", "text index", "image index"),
                          ("#84b9f3", "#519ced", "#1b64be", "#0f4a96")))  # ordinal, validated on light
PAIR_COLORS = {"chat": "#0f4a96", "embedding": "#84b9f3"}  # two ordinal steps, validated
TOKEN_COLORS = {"input": "#0f4a96", "output": "#84b9f3"}
# diverging blue <-> red with a gray midpoint (the palette's light midpoint, one step darker to show on white)
OUTCOME_COLORS = {"better": "#1b64be", "same": "#d5d9e1", "worse": "#ec4647"}


def _open_chart(width: int, height: int, title: str) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" {FONT} font-size="12"><title>{_esc(title)}</title>']


def _legend(names: list[str], colors: dict[str, str], y: float, x: float = 56, step: float = 110,
            per_row: int | None = None) -> str:
    """Swatch + label per name, `per_row` entries per row (rows 18 px apart)."""
    per_row = per_row or len(names) or 1
    pos = lambda i: (x + (i % per_row) * step, y + (i // per_row) * 18)  # noqa: E731
    return "".join(f'<rect class="swatch" x="{pos(i)[0]}" y="{pos(i)[1]}" width="12" height="12" rx="2" '
                   f'fill="{colors[n]}"/><text x="{pos(i)[0] + 18}" y="{pos(i)[1] + 10}" fill="{INK}">'
                   f'{_esc(LABELS.get(n, n))}</text>' for i, n in enumerate(names))


def _axis_max(values: list[float]) -> tuple[float, float]:
    top = max([v for v in values if v is not None] or [1.0]) or 1.0
    step = _nice_step(top / 4)
    return step * math.ceil(top / step), step


def _y_axis(left, top, pw, ph, y_max, step, fmt, label) -> str:
    out = []
    for i in range(round(y_max / step) + 1):
        y = top + ph - ph * (step * i) / y_max
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>'
                   f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" fill="{MUTED}">{fmt.format(step * i)}</text>')
    out.append(f'<text transform="translate(14,{top + ph / 2:.1f}) rotate(-90)" text-anchor="middle" '
               f'fill="{MUTED}">{_esc(label)}</text>')
    return "".join(out)


def scatter_panels(panels: dict[str, dict[str, tuple[float, float]]], *, x_label: str, y_label: str,
                   y_max: float = 1.0, x_fmt: str = "{:.0f}", width: int = 680, height: int = 300,
                   x_ranges: dict[str, dict[str, tuple[float, float]]] | None = None) -> str:
    """Small multiples, one per panel key; one point per method given as (y, x): accuracy first, cost second.
    `x_ranges` adds a horizontal whisker per point (e.g. the interquartile range of the cost)."""
    left, top, bottom, gap = 56, 28, 70, 36
    x_ranges = x_ranges or {}
    pw = (width - left - 16 - gap * (len(panels) - 1)) / len(panels)
    ph = height - top - bottom
    x_max, x_step = _axis_max([x for pts in panels.values() for _, x in pts.values()] +
                              [hi for rs in x_ranges.values() for _, hi in rs.values()])
    out = _open_chart(width, height, f"{y_label} vs {x_label}")
    out.append(_y_axis(left, top, pw, ph, y_max, y_max / 4, "{:.2f}", y_label))
    for i, (panel, points) in enumerate(panels.items()):
        x0 = left + i * (pw + gap)
        out.append(f'<text x="{x0 + pw / 2:.1f}" y="{top - 10}" text-anchor="middle" font-weight="600" '
                   f'fill="{INK}">{_esc(panel)}</text>')
        if i:  # the shared y-axis drew the first panel's grid
            for j in range(5):
                y = top + ph - ph * j / 4
                out.append(f'<line x1="{x0}" x2="{x0 + pw:.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<line x1="{x0}" x2="{x0 + pw:.1f}" y1="{top + ph}" y2="{top + ph}" stroke="{MUTED}"/>')
        n_ticks = round(x_max / x_step)
        for j in sorted({0, n_ticks // 2, n_ticks}):  # three labels per panel: panels sit close together
            x = x0 + pw * (x_step * j) / x_max
            out.append(f'<text x="{x:.1f}" y="{top + ph + 14}" text-anchor="middle" font-size="10" '
                       f'fill="{MUTED}">{x_fmt.format(x_step * j)}</text>')
        for m, (yv, xv) in points.items():
            cx, cy = x0 + pw * xv / x_max, top + ph - ph * min(yv, y_max) / y_max
            if m in x_ranges.get(panel, {}):
                lo, hi = x_ranges[panel][m]
                out.append(f'<line class="iqr" x1="{x0 + pw * lo / x_max:.1f}" x2="{x0 + pw * hi / x_max:.1f}" '
                           f'y1="{cy:.1f}" y2="{cy:.1f}" stroke="{COLORS.get(m, MUTED)}" stroke-width="2">'
                           f'<title>{_esc(LABELS.get(m, m))} · {_esc(panel)}: middle half {x_fmt.format(lo)}–'
                           f'{x_fmt.format(hi)}</title></line>')
            out.append(f'<circle class="pt" cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{COLORS.get(m, MUTED)}" '
                       f'stroke="#fff" stroke-width="2"><title>{_esc(LABELS.get(m, m))} · {_esc(panel)}: '
                       f'{_esc(y_label)} {yv:.2f}, {_esc(x_label)} {x_fmt.format(xv)}</title></circle>')
    out.append(f'<text x="{left + (width - left - 16) / 2:.1f}" y="{top + ph + 32}" text-anchor="middle" '
               f'fill="{MUTED}">{_esc(x_label)}</text>')
    methods = list(dict.fromkeys(m for pts in panels.values() for m in pts))
    out.append(_legend(methods, COLORS, height - 22) + "</svg>")
    return "".join(out)


def line_chart(xs: list, series: dict[str, list[float | None]], *, x_label: str, y_label: str,
               y_max: float = 1.0, width: int = 640, height: int = 260) -> str:
    left, right, top, bottom = 56, 24, 16, 64
    pw, ph = width - left - right, height - top - bottom
    out = _open_chart(width, height, f"{y_label} by {x_label}")
    out.append(_y_axis(left, top, pw, ph, y_max, y_max / 4, "{:.2f}", y_label))
    px = lambda i: left + pw * (i + 0.5) / len(xs)  # noqa: E731
    for i, x in enumerate(xs):
        out.append(f'<text x="{px(i):.1f}" y="{top + ph + 16}" text-anchor="middle" fill="{INK}">{_esc(x)}</text>')
    out.append(f'<text x="{left + pw / 2}" y="{top + ph + 34}" text-anchor="middle" fill="{MUTED}">{_esc(x_label)}'
               f'</text><line x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}" stroke="{MUTED}"/>')
    for m, values in series.items():
        pts = [(px(i), top + ph - ph * min(v, y_max) / y_max, x, v) for i, (x, v) in enumerate(zip(xs, values))
               if v is not None]
        color = COLORS.get(m, MUTED)
        out.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b, _, _ in pts)}" fill="none" '
                   f'stroke="{color}" stroke-width="2"/>')
        out += [f'<circle class="pt" cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="{color}" stroke="#fff" stroke-width="2">'
                f'<title>{_esc(LABELS.get(m, m))} · {_esc(x_label)} {_esc(x)}: {v:.2f}</title></circle>'
                for a, b, x, v in pts]
    out.append(_legend(list(series), COLORS, height - 22) + "</svg>")
    return "".join(out)


def stacked_bars(groups: list[str], parts: dict[str, list[float]], part_colors: dict[str, str], *, y_label: str,
                 fmt: str = "{:.0f}", width: int = 640, height: int = 280) -> str:
    """One vertical bar per group, segments in `parts` order from the baseline up, 2 px surface gaps."""
    left, right, top, bottom = 56, 16, 16, 64
    pw, ph = width - left - right, height - top - bottom
    per_row = max(1, int((width - left) // 120))  # legend entries that fit in one row
    height += 18 * ((len(parts) - 1) // per_row)  # extra legend rows below the plot
    totals = [sum(p[i] for p in parts.values()) for i in range(len(groups))]
    y_max, step = _axis_max(totals)
    band = pw / len(groups)
    bar_w = min(56.0, band * 0.5)
    out = _open_chart(width, height, f"{y_label} by step")
    out.append(_y_axis(left, top, pw, ph, y_max, step, fmt, y_label))
    for gi, group in enumerate(groups):
        x, base = left + gi * band + (band - bar_w) / 2, top + ph
        for name, values in parts.items():
            h = ph * values[gi] / y_max
            if h <= 0:
                continue
            out.append(f'<rect class="seg" x="{x:.1f}" y="{base - h:.1f}" width="{bar_w:.1f}" height="{h:.1f}" '
                       f'fill="{part_colors[name]}" stroke="#fff" stroke-width="2"><title>{_esc(group)} · '
                       f'{_esc(name)}: {fmt.format(values[gi])}</title></rect>')
            base -= h
        out.append(f'<text x="{x + bar_w / 2:.1f}" y="{top + ph + 16}" text-anchor="middle" fill="{INK}">'
                   f'{_esc(group)}</text><text x="{x + bar_w / 2:.1f}" y="{base - 5:.1f}" text-anchor="middle" '
                   f'font-size="10" fill="{MUTED}">{fmt.format(totals[gi])}</text>')
    out.append(f'<line x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}" stroke="{MUTED}"/>')
    rows = (len(parts) - 1) // per_row
    out.append(_legend(list(parts), part_colors, height - 22 - 18 * rows, step=120, per_row=per_row) + "</svg>")
    return "".join(out)


def heatmap(rows: list[str], cols: list[str], values: list[list[float | None]], *, fmt: str = "{:.2f}",
            v_max: float = 1.0) -> str:
    """Rows x columns, one sequential blue; the value is printed in each cell."""
    label_w, cell_w, cell_h, top = 230, 120, 26, 28
    width, height = label_w + cell_w * len(cols) + 16, top + cell_h * len(rows) + 12
    out = _open_chart(width, height, "Hit@1 per document and method")
    for j, c in enumerate(cols):
        out.append(f'<text x="{label_w + cell_w * (j + 0.5)}" y="{top - 10}" text-anchor="middle" font-weight="600" '
                   f'fill="{INK}">{_esc(c)}</text>')
    for i, r in enumerate(rows):
        y = top + i * cell_h
        name = r if len(r) <= 32 else r[:31] + "…"
        out.append(f'<text x="{label_w - 8}" y="{y + 17}" text-anchor="end" font-size="11" fill="{INK}">'
                   f'<title>{_esc(r)}</title>{_esc(name)}</text>')
        for j, v in enumerate(values[i]):
            x = label_w + j * cell_w
            idx = None if v is None else min(len(BLUES) - 1, round(min(v, v_max) / v_max * (len(BLUES) - 1)))
            fill, ink = ("#f1f3f6", MUTED) if idx is None else (BLUES[idx], "#fff" if idx >= 7 else INK)
            out.append(f'<rect class="cell" x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{fill}" '
                       f'stroke="#fff" stroke-width="2"><title>{_esc(r)} · {_esc(cols[j])}: '
                       f'{"n/a" if v is None else fmt.format(v)}</title></rect><text x="{x + cell_w / 2}" '
                       f'y="{y + 17}" text-anchor="middle" fill="{ink}">{"n/a" if v is None else fmt.format(v)}</text>')
    out.append("</svg>")
    return "".join(out)


def bar_panels(panels: dict[str, dict[str, list[float | None]]], *, groups: list[str], y_label: str,
               y_max: float = 1.0, fmt: str = "{:.2f}", width: int = 720, height: int = 280) -> str:
    """Small multiples (one per panel key) of grouped bars: `groups` along x, one bar per method in each group."""
    left, top, bottom, gap = 56, 28, 64, 20
    pw = (width - left - 16 - gap * (len(panels) - 1)) / len(panels)
    ph = height - top - bottom
    out = _open_chart(width, height, f"{y_label} by {' / '.join(groups)}")
    out.append(_y_axis(left, top, pw, ph, y_max, y_max / 4, fmt, y_label))
    methods = [m for m in COLORS if any(m in p for p in panels.values())]
    for i, (panel, series) in enumerate(panels.items()):
        x0, band = left + i * (pw + gap), pw / len(groups)
        out.append(f'<text x="{x0 + pw / 2:.1f}" y="{top - 10}" text-anchor="middle" font-weight="600" '
                   f'fill="{INK}">{_esc(panel)}</text>')
        if i:
            for k in range(5):
                gy = top + ph - ph * k / 4
                out.append(f'<line x1="{x0}" x2="{x0 + pw:.1f}" y1="{gy:.1f}" y2="{gy:.1f}" stroke="{GRID}"/>')
        bar_w = min(18.0, (band * 0.8 - 2 * (len(methods) - 1)) / len(methods))
        for gi, group in enumerate(groups):
            bx = x0 + gi * band + (band - (len(methods) * bar_w + 2 * (len(methods) - 1))) / 2
            for si, m in enumerate(methods):
                v = (series.get(m) or [None] * len(groups))[gi]
                if v is None:
                    continue
                h = ph * min(v, y_max) / y_max
                x = bx + si * (bar_w + 2)
                out.append(f'<path class="bar" d="{_bar_path(x, top + ph - h, bar_w, max(h, 0.5))}" '
                           f'fill="{COLORS[m]}"><title>{_esc(LABELS[m])} · {_esc(panel)} · {_esc(group)}: '
                           f'{fmt.format(v)}</title></path>')
            out.append(f'<text x="{x0 + gi * band + band / 2:.1f}" y="{top + ph + 15}" text-anchor="middle" '
                       f'font-size="11" fill="{INK}">{_esc(group)}</text>')
        out.append(f'<line x1="{x0}" x2="{x0 + pw:.1f}" y1="{top + ph}" y2="{top + ph}" stroke="{MUTED}"/>')
    out.append(_legend(methods, COLORS, height - 22) + "</svg>")
    return "".join(out)


def cost_accuracy(points: dict[str, tuple[float, float, float, float, float]], *, x_label: str,
                  width: int = 640, height: int = 300) -> str:
    """One column per method at its median cost x (with the interquartile range as a line): a filled dot for Hit@1
    and a hollow dot for the answer score, joined, so cost, retrieval and answering read together.
    `points` maps method -> (median x, x q1, x q3, Hit@1, answer score)."""
    left, right, top, bottom = 56, 24, 16, 72
    pw, ph = width - left - right, height - top - bottom
    x_max, x_step = _axis_max([p[2] for p in points.values()])
    out = _open_chart(width, height, f"Accuracy against {x_label}")
    out.append(_y_axis(left, top, pw, ph, 1.0, 0.25, "{:.2f}", "accuracy"))
    px, py = (lambda v: left + pw * v / x_max), (lambda v: top + ph - ph * v)  # noqa: E731
    for j in range(round(x_max / x_step) + 1):
        out.append(f'<text x="{px(x_step * j):.1f}" y="{top + ph + 14}" text-anchor="middle" font-size="10" '
                   f'fill="{MUTED}">{x_step * j:.0f}</text>')
    out.append(f'<line x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}" stroke="{MUTED}"/>'
               f'<text x="{left + pw / 2}" y="{top + ph + 32}" text-anchor="middle" fill="{MUTED}">'
               f'{_esc(x_label)} per question (median; line = middle half)</text>')
    for m, (x, q1, q3, hit, answer) in points.items():
        c = COLORS.get(m, MUTED)
        out.append(f'<line class="iqr" x1="{px(q1):.1f}" x2="{px(q3):.1f}" y1="{py(hit):.1f}" y2="{py(hit):.1f}" '
                   f'stroke="{c}" stroke-width="2" stroke-opacity="0.5"/>'
                   f'<line x1="{px(x):.1f}" x2="{px(x):.1f}" y1="{py(hit):.1f}" y2="{py(answer):.1f}" stroke="{c}" '
                   f'stroke-width="2"/>'
                   f'<circle class="hit" cx="{px(x):.1f}" cy="{py(hit):.1f}" r="6" fill="{c}" stroke="#fff" '
                   f'stroke-width="2"><title>{_esc(LABELS[m])}: Hit@1 {hit:.2f}, {x:.0f} {_esc(x_label)}</title></circle>'
                   f'<circle class="answer" cx="{px(x):.1f}" cy="{py(answer):.1f}" r="6" fill="#fff" stroke="{c}" '
                   f'stroke-width="2.5"><title>{_esc(LABELS[m])}: answer score {answer:.2f}</title></circle>')
    out.append(_legend(list(points), COLORS, height - 22))
    out.append(f'<text x="{width - right}" y="{height - 12}" text-anchor="end" font-size="10.5" fill="{MUTED}">'
               f'● Hit@1   ○ answer score</text></svg>')
    return "".join(out)


# --- distributions: every observation as a dot, the median as a star ---------------------------------------------

def _star(cx: float, cy: float, r: float, color: str, title: str) -> str:
    pts = " ".join(f"{cx + (r if i % 2 == 0 else r * 0.45) * math.sin(math.pi * i / 5):.1f},"
                   f"{cy - (r if i % 2 == 0 else r * 0.45) * math.cos(math.pi * i / 5):.1f}" for i in range(10))
    return (f'<polygon class="median" points="{pts}" fill="{color}" stroke="{INK}" stroke-width="1.2">'
            f'<title>{_esc(title)}</title></polygon>')


def _jitter(j: int) -> float:
    return (j * 0.618034) % 1 - 0.5  # deterministic spread in [-0.5, 0.5): same figure on every run


def dot_strip(panels: dict[str, dict[str, list[float]]], *, y_label: str, fmt: str = "{:.0f}",
              y_max: float | None = None, scale: float = 1.0, width: int = 680, height: int = 300) -> str:
    """Small multiples (one per panel key); in each, one column per method with every value as a dot and the
    median as a star. Values are divided by `scale` for display (e.g. 1000 for ms -> s)."""
    left, top, bottom, gap = 56, 28, 50, 24
    pw = (width - left - 16 - gap * (len(panels) - 1)) / len(panels)
    ph = height - top - bottom
    values = [v / scale for groups in panels.values() for vs in groups.values() for v in vs]
    if y_max:
        step = y_max / 4
    else:
        y_max, step = _axis_max(values)
    out = _open_chart(width, height, f"{y_label}: every question and the median")
    out.append(_y_axis(left, top, pw, ph, y_max, step, fmt if y_max > 4 else "{:.2f}", y_label))
    y = lambda v: top + ph - ph * min(v, y_max) / y_max  # noqa: E731
    for i, (panel, groups) in enumerate(panels.items()):
        x0, band = left + i * (pw + gap), pw / max(len(groups), 1)
        out.append(f'<text x="{x0 + pw / 2:.1f}" y="{top - 10}" text-anchor="middle" font-weight="600" '
                   f'fill="{INK}">{_esc(panel)}</text>')
        if i:
            for k in range(round(y_max / step) + 1):
                gy = top + ph - ph * k / round(y_max / step)
                out.append(f'<line x1="{x0}" x2="{x0 + pw:.1f}" y1="{gy:.1f}" y2="{gy:.1f}" stroke="{GRID}"/>')
        out.append(f'<line x1="{x0}" x2="{x0 + pw:.1f}" y1="{top + ph}" y2="{top + ph}" stroke="{MUTED}"/>')
        for k, (m, vs) in enumerate(groups.items()):
            cx, color = x0 + band * (k + 0.5), COLORS.get(m, MUTED)
            out += [f'<circle class="pt" cx="{cx + _jitter(j) * band * 0.6:.1f}" cy="{y(v / scale):.1f}" r="2.6" '
                    f'fill="{color}" fill-opacity="0.45"/>' for j, v in enumerate(vs)]
            if vs:
                med = median(vs) / scale
                out.append(_star(cx, y(med), 8, color, f"{LABELS.get(m, m)} · {panel}: median {fmt.format(med)} "
                                                       f"(n={len(vs)})"))
    out.append(_legend([m for m in COLORS if any(m in g for g in panels.values())], COLORS, height - 22))
    out.append(f'<text x="{width - 16}" y="{height - 12}" text-anchor="end" font-size="10.5" fill="{MUTED}">'
               f'dot = one question · ★ = median</text></svg>')
    return "".join(out)


# --- diagrams: standalone light cards (white background in both app themes) ------------------------------------

def _open(width: int, height: int, title: str, marker_id: str) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" {FONT} font-size="12"><title>{_esc(title)}</title>'
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
            f'<defs><marker id="{marker_id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker></defs>']


def _box(x, y, w, h, title, lines=(), stroke="#c9ced8", dashed=False, fill="#f6f7f9") -> str:
    """A rounded box: bold title, then muted lines, centred as a block."""
    block = 15 * (1 if title else 0) + 13 * len(lines)
    ty = y + (h - block) / 2 + 11
    dash = ' stroke-dasharray="4 3"' if dashed else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}"'
           f'{dash} stroke-width="{1.6 if stroke != "#c9ced8" else 1}"/>']
    if title:
        out.append(f'<text x="{x + w / 2}" y="{ty:.1f}" text-anchor="middle" font-weight="600" fill="{INK}">'
                   f'{_esc(title)}</text>')
        ty += 15
    for line in lines:
        out.append(f'<text x="{x + w / 2}" y="{ty:.1f}" text-anchor="middle" font-size="10.5" fill="{MUTED}">'
                   f'{_esc(line)}</text>')
        ty += 13
    return "".join(out)


def _arrow(points, marker_id: str, label: str = "") -> str:
    pts = " ".join(f"{x},{y}" for x, y in points)
    out = f'<polyline points="{pts}" fill="none" stroke="{MUTED}" stroke-width="1.4" marker-end="url(#{marker_id})"/>'
    if label:
        (x1, y1), (x2, y2) = points[0], points[1]
        out += (f'<text x="{(x1 + x2) / 2}" y="{(y1 + y2) / 2 - 5}" text-anchor="middle" font-size="10" '
                f'fill="{MUTED}">{_esc(label)}</text>')
    return out


TINT = {"text": "#e3effd", "image": "#fdeadf"}  # light fills for the two indexes (method hue, near white)


def _names(models) -> tuple[str, str, str, str]:
    by = {s.alias: s.display for s in models}
    return by["gen"], by["text-embed"], by["img-embed"], by["judge"]


def system_svg(models) -> str:
    """Clients, rag-api with its tools and storage, the LiteLLM proxy and the models behind it."""
    gen, temb, iemb, judge = _names(models)
    m = "arr-sys"
    out = _open(1010, 320, "System architecture", m)
    out.append(f'<rect x="196" y="10" width="370" height="298" rx="8" fill="none" stroke="#c9ced8" '
               f'stroke-dasharray="5 4"/><text x="381" y="30" text-anchor="middle" font-weight="600" fill="{INK}">'
               f'rag-api (FastAPI, Python 3.12)</text>')
    out += [
        _box(10, 40, 150, 76, "Web UI", ["HTML/JS, SSE", "marked, DOMPurify"]),
        _box(10, 140, 150, 60, "Evaluation", ["eval scripts (HTTP)"]),
        _box(212, 44, 338, 72, "Ingest tools", ["PixelRAG render (poppler, 200 DPI)", "pdftotext · pixelshot (Chromium)"]),
        _box(212, 128, 338, 72, "Retrieval", ["text / image / mixed pipelines, RRF fusion",
                                              "page references, listwise rerank"]),
        _box(212, 212, 338, 84, "Storage", ["SQLite: cases · files · pages · chunks · turns · events",
                                            "FAISS: text index + image index per case", "page images (JPEG) on disk"]),
        _box(604, 50, 170, 96, "LiteLLM proxy", ["aliases: gen · judge", "text-embed · img-embed",
                                                 "logs tokens, latency, tags"]),
        _box(604, 196, 170, 60, "Postgres", ["spend logs → LiteLLM UI"]),
        _box(800, 14, 200, 152, "H100 with vLLM", [gen, "caption · rerank · answer", temb, "text embedding", judge,
                                                   "judge (evaluation only)"]),
        _box(800, 196, 200, 76, "OpenRouter API", [iemb, "image and text+image", "embedding"]),
        _arrow([(160, 78), (194, 78)], m), _arrow([(160, 170), (194, 170)], m),
        _arrow([(566, 98), (602, 98)], m), _arrow([(689, 146), (689, 194)], m),
        _arrow([(774, 90), (798, 90)], m), _arrow([(774, 120), (798, 226)], m),
    ]
    out.append(f'<text x="584" y="90" text-anchor="middle" font-size="9.5" fill="{MUTED}">all</text>'
               f'<text x="584" y="114" text-anchor="middle" font-size="9.5" fill="{MUTED}">calls</text>')
    out.append("</svg>")
    return "".join(out)


def pipeline_svg(models) -> str:
    """Offline: an upload becomes a text index and an image index. Online: three lanes, each searching its own
    index whatever the input, then page references, rerank and the answer, each on that method's own evidence."""
    gen, temb, iemb, _ = _names(models)
    m = "arr-pipe"
    out = _open(1180, 580, "Retrieval pipeline: offline indexing and online questions", m)
    head = lambda y, text: f'<text x="10" y="{y}" font-weight="700" font-size="13" fill="{INK}">{_esc(text)}</text>'  # noqa: E731
    cols = (170, 395, 620, 845, 1030)  # box x positions; widths 200, 200, 200, 160, 140
    # --- offline ---
    out.append(head(22, "OFFLINE — once per upload"))
    out += [
        _box(10, 52, 130, 108, "Upload", ["PDF · HTML · URL"]),
        _box(cols[0], 40, 200, 56, "Extract text", ["pdftotext (PDF)", "pixelshot page text (HTML/URL)"]),
        _box(cols[1], 40, 200, 56, "Chunks", ["800 characters, 100 overlap", "each with its page number"]),
        _box(cols[2], 40, 200, 56, "Text embedding", [temb]),
        _box(cols[3], 40, 160, 56, "TEXT INDEX", ["FAISS, per case"], stroke=COLORS["text"], fill=TINT["text"]),
        _box(cols[0], 116, 200, 56, "Render pages", ["PixelRAG, 200 DPI (PDF)", "pixelshot tiles (HTML/URL)"]),
        _box(cols[1], 116, 200, 56, "Page images", ["one JPEG per page"]),
        _box(cols[2], 116, 200, 56, "Image embedding", [iemb]),
        _box(cols[3], 116, 160, 56, "IMAGE INDEX", ["FAISS, per case"], stroke=COLORS["image"], fill=TINT["image"]),
        _arrow([(140, 90), (168, 68)], m), _arrow([(140, 122), (168, 144)], m),
    ]
    for y in (68, 144):
        out += [_arrow([(cols[i] + 200, y), (cols[i + 1] - 2, y)], m) for i in range(3)]
    out.append(f'<text x="{cols[0]}" y="194" font-size="10.5" fill="{MUTED}">Stored per page: file · page number · '
               f'image · text · printed page numbers (read from the header and footer). The vectors carry no page '
               f'number.</text>')
    out.append(f'<line x1="10" x2="1170" y1="210" y2="210" stroke="#c9ced8" stroke-dasharray="6 4"/>')
    # --- online ---
    out.append(head(236, "ONLINE — every question: text, image, or text + image"))
    lanes = [
        ("text", ("Text RAG", ["image → caption by", gen, f"text (+ caption) → {temb}"]),
         [("TEXT INDEX", "text")], ["on page text"]),
        ("image", ("Image RAG", ["text and/or image →", iemb]), [("IMAGE INDEX", "image")], ["on page images"]),
        ("mix", ("Mixed RAG", ["both encodings:", "text side + image side"]),
         [("TEXT INDEX", "text"), ("IMAGE INDEX", "image")], ["on page images + text"]),
    ]
    for li, (method, (name, encode), indexes, evidence) in enumerate(lanes):
        y = 254 + li * 92
        mid = y + 36
        out.append(_box(cols[0], y, 200, 72, name, encode, stroke=COLORS[method]))
        w, h = 200 / len(indexes), 72 if len(indexes) == 1 else 48  # two halves leave room for the fusion line
        for i, (label, kind) in enumerate(indexes):
            out.append(_box(cols[1] + i * w, y, w - (4 if i == 0 and len(indexes) > 1 else 0), h, label,
                            ["top 10 pages"] if len(indexes) == 1 else [], stroke=COLORS[kind], fill=TINT[kind]))
        if len(indexes) > 1:
            out.append(f'<text x="{cols[1] + 100}" y="{y + 66}" text-anchor="middle" font-size="10.5" '
                       f'fill="{MUTED}">fused by RRF (k=60) → top 10</text>')
        out += [
            _box(cols[2], y, 200, 72, "+ pages named in the question", ["(PDF page or printed number)",
                                                                        "join the candidates"], stroke=COLORS[method]),
            _box(cols[3], y, 160, 72, "rerank", [*evidence, gen], stroke=COLORS[method]),
            _box(cols[4], y, 140, 72, "answer", ["from the top 3 pages", gen], stroke=COLORS[method]),
            _arrow([(140, 424), (155, 424), (155, mid), (cols[0] - 2, mid)], m),
        ]
        out += [_arrow([(cols[i] + (160 if i == 3 else 200), mid), (cols[i + 1] - 2, mid)], m) for i in range(4)]
    out.append(_box(10, 394, 130, 60, "Question", ["text · image ·", "text + image"]))
    out.append(f'<text x="590" y="548" text-anchor="middle" font-size="11" fill="{MUTED}">Each method searches only '
               f'its own index whatever the input type; its reranker and generator see only its own evidence.</text>'
               f'<text x="590" y="566" text-anchor="middle" font-size="11" fill="{MUTED}">Mixed RAG: a page with no '
               f'text layer keeps its image rank for the missing text term. Same models, prompts and k for all '
               f'three.</text>')
    out.append("</svg>")
    return "".join(out)


if __name__ == "__main__":  # python -m eval.figures -> docs/figures/*.svg for the README (models from env)
    from pathlib import Path

    from rag_api.models import model_specs
    out_dir = Path(__file__).resolve().parent.parent / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, svg in (("system", system_svg(model_specs())), ("pipeline", pipeline_svg(model_specs()))):
        (out_dir / f"{name}.svg").write_text(svg + "\n")
