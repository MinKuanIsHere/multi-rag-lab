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


def architecture_svg() -> str:
    """Figure 1: clients -> rag-api/mcp -> LiteLLM -> model endpoints."""
    boxes = [  # (x, y, w, h, title, subtitle)
        (10, 20, 150, 44, "Web UI", "3 columns, SSE"), (10, 80, 150, 44, "Evaluation", "eval scripts"),
        (10, 140, 150, 44, "Hermes Desktop", "MCP client"),
        (210, 50, 170, 104, "rag-api + mcp", "ingest · 3 pipelines · SQLite · FAISS"),
        (430, 72, 130, 60, "LiteLLM proxy", "tags · tokens · latency"),
        (610, 30, 160, 60, "H100 with vLLM", "generation · judge · bge-m3"),
        (610, 114, 160, 60, "OpenRouter API", "voyage-multimodal-3.5"),
    ]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 200" width="780" height="200" role="img" '
           f'{FONT} font-size="12"><title>System architecture</title>'
           f'<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker></defs>']
    for x, y, w, h, title, sub in boxes:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#f6f7f9" stroke="#c9ced8"/>'
                   f'<text x="{x + w / 2}" y="{y + h / 2 - 3}" text-anchor="middle" font-weight="600" fill="{INK}">'
                   f'{_esc(title)}</text><text x="{x + w / 2}" y="{y + h / 2 + 13}" text-anchor="middle" '
                   f'font-size="10.5" fill="{MUTED}">{_esc(sub)}</text>')
    for x1, y1, x2, y2 in ((160, 42, 210, 80), (160, 102, 210, 102), (160, 162, 210, 124),
                           (380, 102, 430, 102), (560, 92, 610, 62), (560, 112, 610, 142)):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{MUTED}" stroke-width="1.5" '
                   f'marker-end="url(#arr)"/>')
    out.append("</svg>")
    return "".join(out)
