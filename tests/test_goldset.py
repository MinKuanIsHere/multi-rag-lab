from PIL import Image

from eval.goldset import extract_query_image, select


def _s(doc, q, pages="[2]", sources="['Chart']", answer="42", fmt="Int"):
    return {"doc_id": doc, "question": q, "answer": answer, "answer_format": fmt,
            "evidence_pages": pages, "evidence_sources": sources}


def test_select_rules():
    samples = [
        _s("a.pdf", "a-chart-1"), _s("a.pdf", "a-chart-2", pages="[3]"), _s("a.pdf", "a-text", sources="['Pure-text (Plain-text)']"),
        _s("b.pdf", "b-table", sources="['Table']"), _s("b.pdf", "b-text", sources="['Pure-text (Plain-text)']"),
        _s("c.pdf", "c-figure", sources="['Figure']"), _s("c.pdf", "c-text", sources="['Pure-text (Plain-text)']"),
        _s("a.pdf", "unanswerable", answer="Not answerable", pages="[]", sources="[]", fmt="None"),
        _s("a.pdf", "multi-page", pages="[2, 5]"),
        _s("long.pdf", "too-long-doc"),
    ]
    page_counts = {"a.pdf": 12, "b.pdf": 18, "c.pdf": 20, "long.pdf": 90}

    rows = select(samples, page_counts)

    questions = {r["question"] for r in rows}
    assert not questions & {"unanswerable", "multi-page", "too-long-doc"}
    assert len(rows) == 4
    assert all(r["input_type"] == "text" for r in rows)
    visual = [r for r in rows if r["visual"]]
    assert len(visual) == 2
    assert {r["doc_id"] for r in rows} <= {"a.pdf", "b.pdf", "c.pdf"}
    assert all(len(r["gold_pages"]) == 1 for r in rows)


def test_extract_query_image_picks_largest(tmp_path, pdf_factory):
    pdf = pdf_factory(["figure page", "no images"], images={1: [300, 100]})
    out = tmp_path / "q.png"

    assert extract_query_image(pdf, 1, out) is True
    assert Image.open(out).size == (300, 300)
    assert extract_query_image(pdf, 2, tmp_path / "none.png") is False


def test_extract_query_image_skips_blank_images(tmp_path, pdf_factory):
    pdf = pdf_factory(["mask only"], images={1: [("blank", 400)]})
    assert extract_query_image(pdf, 1, tmp_path / "q.png") is False


def test_extract_query_image_ignores_soft_masks(tmp_path, pdf_factory):
    pdf = pdf_factory(["mask only"], images={1: [("alpha", 400)]})
    assert extract_query_image(pdf, 1, tmp_path / "q.png") is False
