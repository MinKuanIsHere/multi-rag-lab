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


def _png(tmp_path: Path, name: str, size: int, color: str) -> Path:
    path = tmp_path / name
    Image.new("RGB", (size, size), color).save(path)
    return path


def make_pdf(tmp_path: Path, pages: list[str], images: dict[int, list[int]] | None = None,
             name: str = "doc.pdf") -> Path:
    """One PDF page per string; images maps 1-based page_no -> pixel sizes of square images to embed."""
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for no, text in enumerate(pages, 1):
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text)
        for i, size in enumerate((images or {}).get(no, [])):
            img = _png(tmp_path, f"img_{no}_{i}.png", size, ["red", "blue", "green"][i % 3])
            pdf.image(str(img), x=10, y=80 + i * 60, w=50)
    path = tmp_path / name
    pdf.output(str(path))
    return path


@pytest.fixture
def pdf_factory(tmp_path):
    return lambda pages, images=None, name="doc.pdf": make_pdf(tmp_path, pages, images, name)
