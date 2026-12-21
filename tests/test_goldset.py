from PIL import Image

from eval.goldset import _candidates, build_doc_questions, extract_query_image


def _s(doc, q, pages="[2]", sources="['Chart']", answer="42", fmt="Int"):
    return {"doc_id": doc, "question": q, "answer": answer, "answer_format": fmt,
            "evidence_pages": pages, "evidence_sources": sources}


def _cands():
    samples = [_s("a.pdf", f"chart on {p}", pages=f"[{p}]") for p in (2, 3, 4, 5)]
    samples += [_s("a.pdf", "plain text", pages="[6]", sources="['Pure-text (Plain-text)']"),
                _s("a.pdf", "unanswerable", answer="Not answerable", pages="[]", sources="[]", fmt="None"),
                _s("a.pdf", "multi-page", pages="[2, 5]")]
    return _candidates(samples)


def test_doc_questions_paired():
    rows = build_doc_questions("a.pdf", _cands(), [2, 3, 4, 7, 8, 9], lambda page, out: True)
    assert [r["input_type"] for r in rows].count("text") == 4
    assert [r["input_type"] for r in rows].count("text+image") == 3
    assert [r["input_type"] for r in rows].count("image") == 3
    text = {r["pair"]: r for r in rows if r["input_type"] == "text" and r.get("pair")}
    for r in (r for r in rows if r["input_type"] == "text+image"):
        twin = text[r["pair"]]
        assert (r["question"], r["answer"], r["gold_pages"]) == (twin["question"], twin["answer"], twin["gold_pages"])
        assert r["query_image"]
    assert any(r["question"] == "plain text" for r in rows if r["input_type"] == "text")
    images = [r for r in rows if r["input_type"] == "image"]
    assert [r["gold_pages"] for r in images] == [[7], [8], [9]]
    assert [(r["question"], r["answer"], r["answer_format"]) for r in images] == [(None, str(p), "Int") for p in (7, 8, 9)]


def test_doc_rejected():
    assert build_doc_questions("a.pdf", _cands(), [2, 3, 7, 8, 9], lambda page, out: True) is None


def test_image_only_avoids_paired_pages():
    rows = build_doc_questions("a.pdf", _cands(), [2, 3, 4, 5, 7, 8, 9], lambda page, out: True)
    paired = {r["gold_pages"][0] for r in rows if r["input_type"] == "text+image"}
    assert not paired & {r["gold_pages"][0] for r in rows if r["input_type"] == "image"}


def test_failed_extraction_skips_page():
    rows = build_doc_questions("a.pdf", _cands(), [2, 3, 4, 5, 7, 8, 9], lambda page, out: page != 2)
    assert 2 not in {r["gold_pages"][0] for r in rows if r["input_type"] in ("text+image", "image")}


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
