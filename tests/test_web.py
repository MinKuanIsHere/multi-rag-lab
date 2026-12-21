import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
VENDOR = ("marked.umd.js", "purify.min.js", "mermaid.min.js")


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


def test_ground_truth_copy_present():
    js = (WEB / "app.js").read_text()
    for text in ("Ground truth", "gold at rank", "gold not in top 5"):
        assert text in js
