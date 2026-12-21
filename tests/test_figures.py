import xml.etree.ElementTree as ET

from eval import figures
from rag_api.models import model_specs

NS = "{http://www.w3.org/2000/svg}"


def _parse(svg):
    root = ET.fromstring(svg)
    assert root.find(f"{NS}title") is not None and root.get("role") == "img"
    return svg


def test_system_svg():
    svg = _parse(figures.system_svg())
    for word in ("LiteLLM", "SQLite", "FAISS", "MCP", "H100 with vLLM", "OpenRouter API"):
        assert word in svg, word


def test_methods_svg_names_models():
    specs = model_specs({})
    svg = _parse(figures.methods_svg(specs))
    for word in ("Text RAG", "Image RAG", "Mixed RAG", "RRF", *(s.display for s in specs)):
        assert word in svg, word


def test_methods_svg_follows_models():
    svg = figures.methods_svg(model_specs({"GEN_MODEL": "openai/other-gen"}))
    assert "other-gen" in svg and "Qwen4" not in svg


def test_ingest_svg():
    svg = _parse(figures.ingest_svg())
    for word in ("pdftotext", "200 DPI", "page number"):
        assert word in svg, word
