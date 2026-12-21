import httpx

from eval.run_eval import upload_and_wait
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
