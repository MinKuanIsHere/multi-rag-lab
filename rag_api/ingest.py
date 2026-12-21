"""Turn an uploaded PDF or a URL into pages (image + text) and text chunks in the store."""
import json
import re
import shutil
import subprocess
from pathlib import Path

from pixelrag_render.backends.pdf import render_pdf

from . import config
from .store import Store


class TooManyPages(Exception):
    def __init__(self, pages: int):
        super().__init__(f"PDF has {pages} pages; the limit is {config.MAX_PAGES}")
        self.pages = pages


class UnreadablePdf(Exception):
    """poppler could not open the file (corrupt, encrypted, or not a PDF)."""


def _file_dir(case_id: int, file_id: int) -> Path:
    return config.CASES_DIR / str(case_id) / "files" / str(file_id)


def chunk_text(text: str, size: int = config.CHUNK_CHARS, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + overlap + 1, end)  # prefer a word boundary, keep progress past the overlap
            end = cut if cut > 0 else end
        if text[start:end].strip():
            chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _pdf_pages(pdf: Path) -> int:
    res = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True)
    match = re.search(r"^Pages:\s+(\d+)", res.stdout, re.M)
    if res.returncode != 0 or not match or int(match.group(1)) == 0:
        raise UnreadablePdf(res.stderr.strip())
    return int(match.group(1))


def _pdf_page_text(pdf: Path, page_no: int) -> str:
    return subprocess.run(["pdftotext", "-f", str(page_no), "-l", str(page_no), "-layout", str(pdf), "-"],
                          capture_output=True, text=True, check=True).stdout


def _tiles(tile_dir: Path) -> list[Path]:
    return [tile_dir / name for name in json.loads((tile_dir / "tiles.json").read_text())["tiles"]]


def ingest_pdf(store: Store, case_id: int, file_id: int, pdf_path: Path) -> list[int]:
    try:
        pages = _pdf_pages(pdf_path)
    except UnreadablePdf:
        store.delete_file(file_id)
        raise
    if pages > config.MAX_PAGES:
        store.delete_file(file_id)
        raise TooManyPages(pages)
    out = _file_dir(case_id, file_id)
    out.mkdir(parents=True, exist_ok=True)
    try:
        tile_dir = render_pdf(pdf_path, out, dpi=config.RENDER_DPI)[0]
        page_ids = []
        for page_no, image in enumerate(_tiles(tile_dir), 1):
            text = _pdf_page_text(pdf_path, page_no)
            page_id = store.add_page(case_id, file_id, page_no, str(image), text)
            store.add_chunks(case_id, page_id, chunk_text(text))
            page_ids.append(page_id)
        return page_ids
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        store.delete_file(file_id)
        raise


def ingest_url(store: Store, case_id: int, file_id: int, url: str) -> list[int]:
    out = _file_dir(case_id, file_id)
    out.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["pixelshot", url, "--output", str(out), "--extract-text"], capture_output=True, check=True,
                       timeout=180)
        tile_dir = next(out.glob("*.png.tiles"))
        text_file = tile_dir / "text.md"
        text = text_file.read_text() if text_file.exists() else ""
        page_ids = []
        for page_no, image in enumerate(_tiles(tile_dir), 1):
            # The page text cannot be mapped to tiles, so it is stored once, on tile 1 (spec §3.1).
            page_id = store.add_page(case_id, file_id, page_no, str(image), text if page_no == 1 else "")
            if page_no == 1:
                store.add_chunks(case_id, page_id, chunk_text(text))
            page_ids.append(page_id)
        return page_ids
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        store.delete_file(file_id)
        raise
