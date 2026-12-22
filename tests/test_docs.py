from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
READMES = ("README.md", "README.zh-TW.md")


def test_readmes_show_the_two_diagrams():
    for name in READMES:
        text = (ROOT / name).read_text()
        for fig in ("system", "pipeline"):
            assert f"docs/figures/{fig}.svg" in text, (name, fig)
        assert "methods.svg" not in text and "ingest.svg" not in text and "```mermaid" not in text, name
    for fig in ("system", "pipeline"):
        assert (ROOT / "docs" / "figures" / f"{fig}.svg").stat().st_size > 1000
    assert not (ROOT / "docs" / "figures" / "methods.svg").exists()


def test_readmes_v4():
    en, zh = ((ROOT / name).read_text() for name in READMES)
    for text in (en, zh):
        for word in ("rerank", "RERANK_N", "case_01_", "v0.4"):
            assert word in text, word
    assert "100 questions" in en and " 10 questions" not in en
    assert "Known issues" in en and "已知問題" in zh
    assert "project page" not in en and "專案頁" not in zh
    assert "page references and a listwise rerank" in en and "頁碼感知與 listwise rerank" in zh  # RQ3
    assert "100 題" in zh and "10 題 ×" not in zh and "約 10 題" not in zh


def test_readmes_explain_model_config_and_page_limit():
    for name in READMES:
        text = (ROOT / name).read_text()
        for word in ("GEN_MODEL", "IMG_EMBED_MODEL", "Page 5", "PDF page 4"):
            assert word in text, (name, word)
