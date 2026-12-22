from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
READMES = ("README.md", "README.zh-TW.md")
DESIGNS = ("docs/design.md", "docs/design.zh-TW.md")
PAGES = "https://minkuanishere.github.io/multi-rag-lab/"


def _read(name):
    return (ROOT / name).read_text()


def test_readmes_show_the_two_diagrams():
    for name in READMES:
        text = _read(name)
        for fig in ("pipeline", "system"):
            assert f"docs/figures/{fig}.svg" in text, (name, fig)
        assert text.index("pipeline.svg") < text.index("system.svg"), name  # Figure 1 before Figure 2
        assert "```mermaid" not in text, name
    for fig in ("system", "pipeline"):
        assert (ROOT / "docs" / "figures" / f"{fig}.svg").stat().st_size > 1000


def test_readmes_are_highlights_with_links_and_citation():
    for name in READMES:
        text = _read(name)
        assert "v0.4: every method" not in text and "Known issues" not in text, name  # process details live in docs/
        for link in (f"{PAGES}report.html", PAGES, "docs/report.html", "docs/design"):
            assert link in text, (name, link)
        assert "@misc{multiraglab2026" in text and "github.com/MinKuanIsHere/multi-rag-lab" in text, name
        assert "2606.28344" in text and "@article{wang2026pixelrag" in text, name  # PixelRAG inspired this
        assert "GEN_MODEL" in text, name
    assert "not peer-reviewed" in _read("README.md") and "未經同儕審查" in _read("README.zh-TW.md")


def test_reports_are_published_with_the_docs():
    for name in ("report.html", "report.zh-TW.html"):
        assert (ROOT / "docs" / name).stat().st_size > 50_000, name


def test_design_docs_keep_the_details():
    en, zh = (_read(name) for name in DESIGNS)
    for text in (en, zh):
        for word in ("rerank", "RERANK_N", "case_01_", "GEN_MODEL", "IMG_EMBED_MODEL", "Page 5", "PDF page 4",
                     "figures/pipeline.svg"):
            assert word in text, word
    assert "Known issues" in en and "已知問題" in zh
    assert "page references and a listwise rerank" in en and "頁碼感知與 listwise rerank" in zh
