import pytest
from PIL import Image

from rag_api import config
from rag_api.ingest import TooManyPages, chunk_text, ingest_pdf


def _ingest(store, pdf):
    case = store.create_case("c")
    file_id = store.add_file(case, pdf.name, "pdf", "upload")
    return case, file_id, ingest_pdf(store, case, file_id, pdf)


def test_pdf_pages_and_text_align(store, pdf_factory):
    case, _, page_ids = _ingest(store, pdf_factory(["alpha", "bravo", "charlie"]))
    pages = store.list_pages(case)
    assert [p["id"] for p in pages] == page_ids
    assert [p["page_no"] for p in pages] == [1, 2, 3]
    assert "bravo" in pages[1]["text"]
    for p in pages:
        Image.open(p["image_path"]).verify()


def test_ingest_records_render_and_text_time(store, pdf_factory):
    case = store.create_case("c")
    pdf = pdf_factory(["alpha", "bravo"])
    file_id = store.add_file(case, pdf.name, "pdf", "upload")
    steps = {}
    ingest_pdf(store, case, file_id, pdf, steps=steps)
    assert steps["render_ms"] > 0 and steps["text_ms"] >= 0


def test_chunks_belong_to_their_page(store, pdf_factory):
    long_text = " ".join(f"word{i}" for i in range(400))
    case, _, page_ids = _ingest(store, pdf_factory(["", long_text]))
    chunks = store.list_chunks(case)
    assert len(chunks) > 1
    assert {c["page_id"] for c in chunks} == {page_ids[1]}
    assert all(c["text"].strip() for c in chunks)


def test_chunk_text_overlap():
    chunks = chunk_text("x" * 2000)
    assert all(len(c) <= 800 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert a[-100:] == b[:100]


def test_too_many_pages_rejected_without_side_effects(store, pdf_factory):
    case = store.create_case("c")
    file_id = store.add_file(case, "big.pdf", "pdf", "upload")
    with pytest.raises(TooManyPages) as err:
        ingest_pdf(store, case, file_id, pdf_factory(["p"] * 61))
    assert err.value.pages == 61
    assert store.list_pages(case) == []
    assert not (config.CASES_DIR / str(case) / "files" / str(file_id)).exists()


def test_scanned_pdf_has_pages_but_no_chunks(store, pdf_factory):
    case, _, page_ids = _ingest(store, pdf_factory([""], images={1: [300]}))
    assert len(page_ids) == 1
    assert store.list_chunks(case) == []
