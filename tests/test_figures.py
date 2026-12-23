import re
import xml.etree.ElementTree as ET

from eval import figures
from rag_api.models import model_specs

NS = "{http://www.w3.org/2000/svg}"


def _parse(svg):
    root = ET.fromstring(svg)
    assert root.find(f"{NS}title") is not None and root.get("role") == "img"
    return svg


def test_system_svg_names_tools_and_models():
    specs = model_specs({})
    svg = _parse(figures.system_svg(specs))
    for word in ("LiteLLM", "SQLite", "FAISS", "PixelRAG", "pdftotext", "pixelshot", "H100 with vLLM",
                 "OpenRouter API", *(s.display for s in specs)):
        assert word in svg, word
    assert "MCP" not in svg and "Hermes" not in svg


def test_pipeline_svg_offline_and_online():
    specs = model_specs({})
    svg = _parse(figures.pipeline_svg(specs))
    for word in ("OFFLINE", "ONLINE", "TEXT INDEX", "IMAGE INDEX", "Text RAG", "Image RAG", "Mixed RAG", "RRF",
                 "rerank", "pages named in the question", "200 DPI", "pdftotext",
                 *(s.display for s in specs if s.alias != "judge")):
        assert word in svg, word


def test_pipeline_svg_follows_models():
    svg = figures.pipeline_svg(model_specs({"GEN_MODEL": "openai/other-gen"}))
    assert "other-gen" in svg and "Qwen4" not in svg


def test_scatter_panels():
    panels = {"text": {"text": (0.5, 600), "image": (0.8, 2300), "mix": (0.6, 2800)},
              "image": {"text": (0.3, 650), "image": (0.9, 2400), "mix": (0.9, 2900)}}
    svg = _parse(figures.scatter_panels(panels, x_label="Median input tokens", y_label="Hit@1"))
    assert svg.count('class="pt"') == 6 and svg.count('class="swatch"') == 3
    assert "Image RAG · image: Hit@1 0.90, Median input tokens 2400" in svg


def test_line_chart():
    svg = _parse(figures.line_chart([1, 2, 3], {"text": [0.4, 0.6, None], "image": [0.8, 0.9, 1.0]},
                                    x_label="k", y_label="Hit@k"))
    assert svg.count('class="pt"') == 5 and svg.count("<polyline") == 2 and svg.count('class="swatch"') == 2


def test_stacked_bars():
    parts = {"retrieve": [10, 20], "rerank": [200, 900]}
    svg = _parse(figures.stacked_bars(["Text RAG", "Image RAG"], parts, {"retrieve": "#84b9f3", "rerank": "#0f4a96"},
                                      y_label="ms", fmt="{:.0f}"))
    assert svg.count('class="seg"') == 4 and svg.count('class="swatch"') == 2


def test_dot_strip_marks_every_value_and_the_median():
    panels = {"text": {"text": [1.0, 2.0, 3.0], "image": [4.0, 6.0]}, "image": {"text": [1.5], "image": []}}
    svg = _parse(figures.dot_strip(panels, y_label="seconds", fmt="{:.0f}"))
    assert svg.count('class="pt"') == 6 and svg.count('class="median"') == 3  # no star for an empty group
    assert "Text RAG · text: median 2" in svg and svg.count('class="swatch"') == 2


def test_scatter_with_ranges():
    svg = _parse(figures.scatter_panels({"text": {"text": (0.5, 600)}}, x_label="tokens", y_label="Hit@1",
                                        x_ranges={"text": {"text": (400, 900)}}))
    assert svg.count('class="iqr"') == 1


def test_bar_panels():
    panels = {"text": {"text": [0.3, 0.4, 0.1], "image": [1.0, 1.0, 0.5]}, "image": {"text": [0.2, 0.2, 0.2]}}
    svg = _parse(figures.bar_panels(panels, groups=["Hit@1", "MRR", "Answer"], y_label="score"))
    assert svg.count('class="bar"') == 9 and "Image RAG · text · MRR: 1.00" in svg


def test_cost_accuracy():
    svg = _parse(figures.cost_accuracy({"text": (4000, 3000, 5000, 0.3, 0.1), "image": (9000, 7000, 12000, 1.0, 0.7)},
                                       x_label="input tokens"))
    assert svg.count('class="hit"') == 2 and svg.count('class="answer"') == 2 and svg.count('class="iqr"') == 2


def test_stacked_legend_wraps_in_a_narrow_chart():
    parts = {name: [1.0] for name in ("caption", "embed_query", "retrieve", "rerank", "generate")}
    svg = _parse(figures.stacked_bars(["Text RAG"], parts, figures.STEP_COLORS, y_label="s", width=360))
    xs = [float(x) for x in re.findall(r'class="swatch" x="([\d.]+)"', svg)]
    assert len(xs) == 5 and max(xs) + 100 <= 360  # every legend entry fits inside the chart


def test_heatmap():
    svg = _parse(figures.heatmap(["a.pdf", "b.pdf"], ["Text RAG", "Image RAG"], [[0.5, 1.0], [None, 0.0]]))
    assert svg.count('class="cell"') == 4 and "0.50" in svg and "n/a" in svg

