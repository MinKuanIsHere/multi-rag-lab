from pathlib import Path

import pytest
from fpdf import FPDF
from PIL import Image

from rag_api import config
from rag_api.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "rag.db")


@pytest.fixture(autouse=True)
def cases_dir(tmp_path, monkeypatch):
    """Keep every test's case files inside its own tmp dir."""
    path = tmp_path / "cases"
    monkeypatch.setattr(config, "CASES_DIR", path)
    return path


def _png(tmp_path: Path, name: str, size: int, kind: str) -> Path:
    path = tmp_path / name
    gradient = Image.radial_gradient("L").resize((size, size))
    if kind == "blank":
        img = Image.new("RGB", (size, size), "white")
    elif kind == "alpha":  # white pixels whose only content is the alpha channel -> PDF soft mask
        img = Image.new("RGBA", (size, size), "white")
        img.putalpha(gradient)
    else:
        img = gradient.convert("RGB")
    img.save(path)
    return path


def make_pdf(tmp_path: Path, pages: list[str], images: dict[int, list] | None = None,
             name: str = "doc.pdf") -> Path:
    """One PDF page per string; images maps 1-based page_no -> square image sizes in pixels
    (an int is a gradient picture, ("blank", n) all white, ("alpha", n) white with a gradient alpha mask)."""
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for no, text in enumerate(pages, 1):
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text)
        for i, spec in enumerate((images or {}).get(no, [])):
            kind, size = spec if isinstance(spec, tuple) else ("picture", spec)
            img = _png(tmp_path, f"img_{no}_{i}.png", size, kind)
            pdf.image(str(img), x=10, y=80 + i * 60, w=50)
    path = tmp_path / name
    pdf.output(str(path))
    return path


@pytest.fixture
def pdf_factory(tmp_path):
    return lambda pages, images=None, name="doc.pdf": make_pdf(tmp_path, pages, images, name)
