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
