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
    """Three lanes x four steps; each box says what is embedded or retrieved and which model does it."""
    by = {s.alias: s.display for s in models}
    gen, temb, iemb, judge = by["gen"], by["text-embed"], by["img-embed"], by["judge"]
    m = "arr-met"
    out = _open(900, 330, "How the three methods differ", m)
    cols = [(115, "1 Caption (only with a query image)"), (310, "2 Embed the query"), (505, "3 Retrieve pages"),
            (700, "4 Generate the answer")]
    for x, head in cols:
        out.append(f'<text x="{x + 90}" y="24" text-anchor="middle" font-weight="600" fill="{INK}">{_esc(head)}</text>')
    lanes = [  # model names go on their own line: they can be long
        ("text", [("query image → caption", gen), ("question + caption →", temb),
                  ("top-5 text chunks → pages", "FAISS text index"), ("top-3 pages as text →", gen)]),
        ("image", [("none: the image", "is embedded directly"), ("question + image →", iemb),
                   ("top-5 page images", "FAISS image index"), ("top-3 page images", "+ query image →", gen)]),
        ("mix", [("caption for the text side", gen), (f"text side → {temb}", "image side →", iemb),
                 ("both rankings fused", "RRF k=60"), ("top-3 page images + text", "+ query image →", gen)]),
    ]
    for li, (method, steps) in enumerate(lanes):
        y = 40 + li * 84
        out.append(f'<rect x="10" y="{y}" width="6" height="68" rx="2" fill="{COLORS[method]}"/>'
                   f'<text x="24" y="{y + 39}" font-weight="600" fill="{INK}">{LABELS[method]}</text>')
        for si, (x, _) in enumerate(cols):
            out.append(_box(x, y, 180, 68, "", steps[si], stroke=COLORS[method],
                            dashed=method == "image" and si == 0))
            if si < 3:
                out.append(_arrow([(x + 180, y + 34), (x + 193, y + 34)], m))
    out.append(f'<text x="450" y="306" text-anchor="middle" font-size="11" fill="{MUTED}">'
               f'Same generator, prompt and k for all three. Evaluation only: answers are scored by {_esc(judge)} '
               f'(judge).</text>')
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
    out.append(f'<rect x="450" y="232" width="440" height="40" rx="6" fill="#ffffff" stroke="#c9ced8" '
               f'stroke-dasharray="4 3"/><text x="670" y="249" text-anchor="middle" font-size="11" fill="{MUTED}">'
               f'Stored per page: file, page number, image, text.</text><text x="670" y="263" text-anchor="middle" font-size="11" fill="{MUTED}">'
               f'The vectors themselves carry no page number.</text>')
    out.append("</svg>")
    return "".join(out)


if __name__ == "__main__":  # python -m eval.figures -> docs/figures/*.svg for the README (models from env)
    from pathlib import Path

    from rag_api.models import model_specs
    out_dir = Path(__file__).resolve().parent.parent / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, svg in (("system", system_svg()), ("methods", methods_svg(model_specs())), ("ingest", ingest_svg())):
        (out_dir / f"{name}.svg").write_text(svg + "\n")
