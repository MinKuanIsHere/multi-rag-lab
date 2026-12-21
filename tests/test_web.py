import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
VENDOR = ("marked.umd.js", "purify.min.js")


def test_no_mermaid():
    for name in ("index.html", "app.js"):
        assert "mermaid" not in (WEB / name).read_text(), name
    assert not (WEB / "vendor" / "mermaid.min.js").exists()


def test_ui_copy_is_english():
    for name in ("index.html", "app.js"):
        text = (WEB / name).read_text().replace("繁體中文", "")  # the one deliberate link to the zh-TW report
        cjk = re.findall(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]+", text)
        assert not cjk, f"{name}: {cjk}"


def test_vendor_scripts_local():
    index = (WEB / "index.html").read_text()
    for name in VENDOR:
        assert f'src="/static/vendor/{name}"' in index
        assert (WEB / "vendor" / name).stat().st_size > 10_000
    assert not re.search(r'(src|href)="https?://', index)


def test_model_output_is_sanitized():
    for line in (WEB / "app.js").read_text().splitlines():
        if ".innerHTML" in line and "=" in line.split(".innerHTML", 1)[1][:3]:
            assert "DOMPurify.sanitize(" in line, line


def test_no_report_copy_present():
    assert "No report yet" in (WEB / "app.js").read_text()


def test_data_access_goes_through_source():
    js = (WEB / "app.js").read_text()
    start, end = js.index("// live source start"), js.index("// live source end")
    assert "fetch(" not in js[:start] + js[end:]
    assert "EventSource(" not in js[:start] + js[end:]


def test_async_views_guard_against_session_switch():
    """After every await that loads a session, the code checks it is still the open session."""
    js = (WEB / "app.js").read_text()
    open_case = js[js.index("async function openCase"):js.index("function followTurn")]
    after_get = open_case[open_case.index("await source.getCase(id)"):]
    assert after_get.index("if (id !== state.caseId) return;") < after_get.index("replaceChildren")
    upload = js[js.index("async function uploadFiles"):js.index("async function addUrl")]
    assert "const id = state.caseId;" in upload and "source.upload(id," in upload
    ask = js[js.index("async function ask"):js.index("// ---------------------------------------------------------------- wiring")]
    assert "const id = state.caseId;" in ask and "if (id !== state.caseId) return;" in ask


def test_ground_truth_copy_present():
    js = (WEB / "app.js").read_text()
    for text in ("Ground truth", "gold at rank", "gold not in top 5"):
        assert text in js
