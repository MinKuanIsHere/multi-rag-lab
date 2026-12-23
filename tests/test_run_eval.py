import httpx

from eval.run_eval import _summarise, case_title, upload_and_wait


def _ret(stage, nos, **kw):
    return {"type": "retrieval", "method": "mix", "stage": stage, "pages": [{"page_no": n} for n in nos], **kw}


def test_summarise_stages():
    events = [_ret("retrieve_plain", [3, 1]), _ret("retrieve", [1, 3]), _ret("page_ref", [5, 1, 3], refs=[55]),
              {"type": "rerank_fallback", "method": "mix"}, _ret("rerank", [5, 1, 3]),
              {"type": "step_end", "method": "mix", "step": "rerank", "ms": 900},
              {"type": "done", "method": "mix", "total_ms": 2000, "tokens": {"in": 10, "out": 2}, "llm_calls": 2}]
    s = _summarise(events, "mix")
    assert s["stage_rankings"] == {"retrieve_plain": [3, 1], "retrieve": [1, 3], "page_ref": [5, 1, 3],
                                   "rerank": [5, 1, 3]}
    assert s["page_refs"] == [5] and s["rerank_fallback"] is True
    assert s["ranked_page_nos"] == [5, 1, 3] and s["step_ms"] == {"rerank": 900}


async def test_measure_ingest_records_steps_and_cleans_up(store, pdf_factory):
    from eval.measure_ingest import measure
    app = create_app(store=store, gateway=FakeGateway())
    pdf = pdf_factory(["alpha", "bravo"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        out = await measure(client, [pdf])
    row = out[pdf.name]
    assert row["pages"] == 2 and row["ms"] >= 0
    assert {"render_ms", "text_ms", "text_index_ms", "image_index_ms", "image_index_tokens"} <= set(row["steps"])
    assert store.list_cases() == []


def test_image_page_pred():
    from eval.run_eval import image_page_pred
    assert image_page_pred("Page 3. This page shows three people") == "3"
    assert image_page_pred("This image is shown on page 7 (p.7). The page displays") == "7"
    assert image_page_pred("這張圖在第五頁") == "5"
    assert image_page_pred("Based on the provided pages, the image cannot be found.") == "Not answerable"


def test_rescore_image_only(tmp_path):
    import json
    from eval.run_eval import rescore_image_only
    gold = {"d1": {"id": "d1", "input_type": "image", "answer": "3", "answer_format": "Int"},
            "d2": {"id": "d2", "input_type": "text", "answer": "x", "answer_format": "Str"}}
    rows = [{"round": 1, "id": "d1", "answer": "Page 3. A slide", "pred": "3: a slide", "score": 0.0, "error": None},
            {"round": 2, "id": "d1", "answer": "Page 3.", "pred": None, "score": None, "error": None},
            {"round": 1, "id": "d2", "answer": "x", "pred": "x", "score": 1.0, "error": None}]
    out = rescore_image_only(rows, gold)
    assert (out[0]["pred"], out[0]["score"]) == ("3", 1.0)
    assert out[1]["score"] is None and out[2] == rows[2]  # only round-1 image-only rows are scored


def test_case_title():
    assert case_title(3, "GPL-Graduate-Studies-Professional-Learning-Brochure-Jul-2021.pdf") == \
        "case_03_gpl-graduate-studies-pro"
from rag_api.app import create_app
from tests.fakes import FakeGateway


async def test_upload_and_wait_returns_ready_file(store, pdf_factory):
    app = create_app(store=store, gateway=FakeGateway())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        case = (await client.post("/cases", json={"title": "eval-x", "source": "eval"})).json()["id"]
        row = await upload_and_wait(client, case, pdf_factory(["alpha", "bravo"]))
        assert row["status"] == "ready" and row["pages"] == 2 and row["ingest_ms"] >= 0
        turn = await client.post(f"/cases/{case}/turns", data={"text": "alpha?"})
        assert turn.status_code == 200  # no 409: the case is indexed once upload_and_wait returns
