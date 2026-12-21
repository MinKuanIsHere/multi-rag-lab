"""Inline SVG figures for the report: grouped bar charts and the architecture diagram. No chart library.

Series colours are the validated default categorical slots 1-3 (blue, orange, aqua; light-surface steps),
the same order and hues the UI uses, so a method keeps its colour everywhere."""
import html
import math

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
STEP_COLORS = dict(zip(("caption", "embed_query", "retrieve", "rerank", "generate"),
                       ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96")))  # ordinal, validated on light
BUCKET_COLORS = {"rank 1": "#0f4a96", "ranks 2-5": "#257de0", "not in top 5": "#84b9f3"}  # ordinal, validated


def _open_chart(width: int, height: int, title: str) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" {FONT} font-size="12"><title>{_esc(title)}</title>']


def _legend(names: list[str], colors: dict[str, str], y: float, x: float = 56, step: float = 110) -> str:
    return "".join(f'<rect class="swatch" x="{x + i * step}" y="{y}" width="12" height="12" rx="2" '
                   f'fill="{colors[n]}"/><text x="{x + i * step + 18}" y="{y + 10}" fill="{INK}">'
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
                   y_max: float = 1.0, x_fmt: str = "{:.0f}", width: int = 680, height: int = 300) -> str:
    """Small multiples, one per panel key; one point (x, y) per method. Points are (y, x) in the input order
    (accuracy first, cost second) so callers can pass findings.tradeoff values directly."""
    left, top, bottom, gap = 56, 28, 70, 36
    pw = (width - left - 16 - gap * (len(panels) - 1)) / len(panels)
    ph = height - top - bottom
    x_max, x_step = _axis_max([x for pts in panels.values() for _, x in pts.values()])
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
    out.append(_legend(list(parts), part_colors, height - 22, step=120) + "</svg>")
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


# --- diagrams: standalone light cards (white background in both app themes) ------------------------------------

def _open(width: int, height: int, title: str, marker_id: str) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" {FONT} font-size="12"><title>{_esc(title)}</title>'
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
            f'<defs><marker id="{marker_id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker></defs>']


def _box(x, y, w, h, title, lines=(), stroke="#c9ced8", dashed=False) -> str:
    """A rounded box: bold title, then muted lines, centred as a block."""
    block = 15 * (1 if title else 0) + 13 * len(lines)
    ty = y + (h - block) / 2 + 11
    dash = ' stroke-dasharray="4 3"' if dashed else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#f6f7f9" stroke="{stroke}"'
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


def system_svg() -> str:
    """Who talks to whom: clients, the rag_api package, storage, the LiteLLM proxy and the model endpoints."""
    m = "arr-sys"
    out = _open(900, 330, "System architecture", m)
    out.append(f'<rect x="196" y="10" width="228" height="208" rx="8" fill="none" stroke="#c9ced8" '
               f'stroke-dasharray="5 4"/><text x="310" y="211" text-anchor="middle" font-size="10" fill="{MUTED}">'
               f'rag_api package (shared code)</text>')
    out += [
        _box(10, 20, 150, 48, "Web UI", ["browser · chat · files"]),
        _box(10, 82, 150, 48, "Evaluation", ["eval scripts"]),
        _box(10, 150, 150, 48, "Hermes Desktop", ["MCP client"]),
        _box(212, 22, 196, 104, "rag-api", ["HTTP + SSE", "cases · files · turns · events", "ingest · 3 RAG pipelines"]),
        _box(212, 140, 196, 56, "mcp", ["MCP tools: create_case,", "ingest, ask"]),
        _box(196, 256, 228, 60, "SQLite", ["cases · files · pages · chunks", "turns · events (SSE replay)"]),
        _box(450, 256, 196, 60, "FAISS + page images", ["per case, on disk"]),
        _box(470, 40, 170, 76, "LiteLLM proxy", ["model aliases · tags", "tokens · latency"]),
        _box(470, 150, 170, 56, "Postgres", ["spend logs → LiteLLM UI"]),
        _box(690, 22, 200, 64, "H100 with vLLM", ["generation · judge", "text embedding"]),
        _box(690, 120, 200, 64, "OpenRouter API", ["image embedding"]),
        _arrow([(160, 44), (210, 44)], m), _arrow([(160, 106), (210, 106)], m),
        _arrow([(160, 174), (210, 174)], m),
        _arrow([(310, 218), (310, 254)], m), _arrow([(400, 218), (500, 254)], m),
        _arrow([(424, 78), (468, 78)], m), _arrow([(555, 116), (555, 148)], m),
        _arrow([(640, 64), (688, 54)], m), _arrow([(640, 96), (688, 150)], m),
    ]
    out.append("</svg>")
    return "".join(out)


def methods_svg(models) -> str:
    """Three lanes x five steps; each box says what is embedded, retrieved or reranked and which model does it."""
    by = {s.alias: s.display for s in models}
    gen, temb, iemb, judge = by["gen"], by["text-embed"], by["img-embed"], by["judge"]
    m = "arr-met"
    out = _open(1080, 350, "How the three methods differ", m)
    cols = [(110, "1 Caption (query image only)"), (303, "2 Embed the query"), (496, "3 Retrieve 10 pages"),
            (689, "4 Rerank"), (882, "5 Generate the answer")]
    for x, head in cols:
        out.append(f'<text x="{x + 90}" y="24" text-anchor="middle" font-weight="600" fill="{INK}">{_esc(head)}</text>')
    lanes = [  # model names go on their own line: they can be long
        ("text", [("query image → caption", gen), ("question + caption →", temb),
                  ("top text chunks → pages", "FAISS text index"), ("10 candidates as text", "ranked by", gen),
                  ("top-3 pages as text →", gen)]),
        ("image", [("none: the image", "is embedded directly"), ("question + image →", iemb),
                   ("top page images", "FAISS image index"), ("10 candidates as images", "ranked by", gen),
                   ("top-3 page images", "+ query image →", gen)]),
        ("mix", [("caption for the text side", gen), (f"text side → {temb}", "image side →", iemb),
                 ("both rankings fused (RRF k=60);", "text-less pages keep", "their image rank"),
                 ("10 candidates as", "images + text, ranked by", gen),
                 ("top-3 page images + text", "+ query image →", gen)]),
    ]
    for li, (method, steps) in enumerate(lanes):
        y = 40 + li * 84
        out.append(f'<rect x="10" y="{y}" width="6" height="68" rx="2" fill="{COLORS[method]}"/>'
                   f'<text x="24" y="{y + 39}" font-weight="600" fill="{INK}">{LABELS[method]}</text>')
        for si, (x, _) in enumerate(cols):
            out.append(_box(x, y, 180, 68, "", steps[si], stroke=COLORS[method],
                            dashed=method == "image" and si == 0))
            if si < 4:
                out.append(_arrow([(x + 180, y + 34), (x + 193, y + 34)], m))
    out.append(f'<text x="540" y="306" text-anchor="middle" font-size="11" fill="{MUTED}">'
               f'Page references: pages a question names ("page 5", "slide 12", also in Chinese) join the candidates before rerank '
               f'(PDF page number or printed page number).</text>'
               f'<text x="540" y="324" text-anchor="middle" font-size="11" fill="{MUTED}">'
               f'Same generator, reranker, prompt and k for all three. Evaluation only: answers are scored by '
               f'{_esc(judge)} (judge).</text>')
    out.append("</svg>")
    return "".join(out)


def ingest_svg() -> str:
    """Upload -> page images + page text -> chunks -> the two per-case indices."""
    m = "arr-ing"
    out = _open(900, 300, "Ingest pipeline", m)
    out += [
        _box(10, 40, 150, 56, "PDF", ["max 60 pages"]),
        _box(10, 170, 150, 56, "HTML / URL", ["page screenshot"]),
        _box(210, 10, 190, 56, "PixelRAG render", ["200 DPI, 1 JPEG per page"]),
        _box(210, 80, 190, 56, "pdftotext", ["text layer, per page"]),
        _box(210, 170, 190, 56, "pixelshot", ["screenshot tiles + page text"]),
        _box(450, 10, 190, 56, "Page images", ["one per page"]),
        _box(450, 110, 190, 66, "Chunks", ["800 chars, 100 overlap", "each with its page number"]),
        _box(690, 10, 200, 56, "Image index (FAISS)", ["multimodal page embedding"]),
        _box(690, 110, 200, 66, "Text index (FAISS)", ["text embedding per chunk", "hit → page"]),
        _arrow([(160, 60), (208, 40)], m), _arrow([(160, 76), (208, 106)], m),
        _arrow([(160, 198), (208, 198)], m),
        _arrow([(400, 38), (448, 38)], m), _arrow([(400, 108), (448, 136)], m),
        _arrow([(400, 186), (448, 46)], m), _arrow([(400, 206), (448, 160)], m),
        _arrow([(640, 38), (688, 38)], m), _arrow([(640, 143), (688, 143)], m),
    ]
    note = ("Stored per page: file, page number, image, text.", "The vectors themselves carry no page number;",
            "printed page numbers are read from the header and footer text.")
    out.append('<rect x="450" y="226" width="440" height="56" rx="6" fill="#ffffff" stroke="#c9ced8" '
               'stroke-dasharray="4 3"/>' + "".join(
                   f'<text x="670" y="{243 + 14 * i}" text-anchor="middle" font-size="11" fill="{MUTED}">{_esc(t)}</text>'
                   for i, t in enumerate(note)))
    out.append("</svg>")
    return "".join(out)


if __name__ == "__main__":  # python -m eval.figures -> docs/figures/*.svg for the README (models from env)
    from pathlib import Path

    from rag_api.models import model_specs
    out_dir = Path(__file__).resolve().parent.parent / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, svg in (("system", system_svg()), ("methods", methods_svg(model_specs())), ("ingest", ingest_svg())):
        (out_dir / f"{name}.svg").write_text(svg + "\n")
