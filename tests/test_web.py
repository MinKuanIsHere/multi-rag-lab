import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"


def test_ui_copy_is_english():
    for name in ("index.html", "app.js"):
        cjk = re.findall(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]+", (WEB / name).read_text())
        assert not cjk, f"{name}: {cjk}"
