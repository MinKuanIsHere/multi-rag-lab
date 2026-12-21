import asyncio
import io
import json
import threading

import httpx
import pytest
from PIL import Image

from rag_api import app as app_module
from rag_api import config
from rag_api.app import create_app
from tests.fakes import FakeGateway


@pytest.fixture
async def client(store):
    app = create_app(store=store, gateway=FakeGateway())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        yield c


async def _case(client, title="c"):
    return (await client.post("/cases", json={"title": title})).json()["id"]


async def _upload(client, case, pdf):
    return await client.post(f"/cases/{case}/files", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})


async def _sse(client, turn, stop_after=None):
    """Collect SSE events until three `done` (or stop_after events)."""
    events = []
    async with client.stream("GET", f"/turns/{turn}/events") as resp:
        async for line in resp.aiter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
                if stop_after and len(events) >= stop_after:
                    break
                if sum(e["type"] == "done" for e in events) == 3:
                    break
    return events


def _png(width, height):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), "red").save(buf, "PNG")
    return buf.getvalue()


async def test_upload_ask_stream_roundtrip(client, pdf_factory):
    case = await _case(client)
    up = await _upload(client, case, pdf_factory(["alpha", "bravo"]))
    assert up.status_code == 200 and up.json()["pages"] == 2

    turn = (await client.post(f"/cases/{case}/turns", data={"text": "bravo?"})).json()["turn_id"]
    events = await _sse(client, turn)

    detail = (await client.get(f"/cases/{case}")).json()
    assert len(detail["turns"]) == 1
    assert [e["seq"] for e in detail["turns"][0]["events"]] == [e["seq"] for e in events]


async def test_ask_without_pages_is_409(client):
    case = await _case(client)
    resp = await client.post(f"/cases/{case}/turns", data={"text": "hi"})
    assert resp.status_code == 409
    assert resp.json()["detail"] == "case has no indexed pages yet"


async def test_turn_completes_after_client_disconnects(client, store, pdf_factory):
    case = await _case(client)
    await _upload(client, case, pdf_factory(["alpha"]))
    turn = (await client.post(f"/cases/{case}/turns", data={"text": "alpha?"})).json()["turn_id"]
    await _sse(client, turn, stop_after=1)

    for _ in range(50):
        if sum(e["type"] == "done" for e in store.events_after(turn, 0)) == 3:
            break
        await asyncio.sleep(0.1)
    assert sum(e["type"] == "done" for e in store.events_after(turn, 0)) == 3


async def test_bad_query_image(client, pdf_factory):
    case = await _case(client)
    await _upload(client, case, pdf_factory(["alpha"]))
    bad = await client.post(f"/cases/{case}/turns", files={"image": ("q.png", b"not an image", "image/png")})
    assert (bad.status_code, bad.json()["detail"]) == (400, "invalid image")
    huge = await client.post(f"/cases/{case}/turns", files={"image": ("q.png", _png(6000, 6000), "image/png")})
    assert (huge.status_code, huge.json()["detail"]) == (400, "image too large")


async def test_page_image_scoped_to_case(client, store, pdf_factory):
    a, b = await _case(client, "a"), await _case(client, "b")
    await _upload(client, a, pdf_factory(["alpha"]))
    page_a = store.list_pages(a)[0]["id"]
    assert (await client.get(f"/cases/{a}/pages/{page_a}.jpg")).status_code == 200
    assert (await client.get(f"/cases/{b}/pages/{page_a}.jpg")).status_code == 404


async def test_html_upload_is_rendered_and_text_extracted(client, store):
    case = await _case(client)
    html = b"<html><body><h1>Zebra handbook</h1><p>unique-marker-7731 lives here.</p></body></html>"
    resp = await client.post(f"/cases/{case}/files", files={"file": ("page.html", html, "text/html")})
    assert resp.status_code == 200 and resp.json()["pages"] >= 1
    assert any("unique-marker-7731" in c["text"] for c in store.list_chunks(case))


async def test_upload_too_many_pages_is_413(client, pdf_factory):
    case = await _case(client)
    resp = await _upload(client, case, pdf_factory(["p"] * 61))
    assert resp.status_code == 413
    assert resp.json()["detail"] == "PDF has 61 pages; the limit is 60"
    assert (await client.get(f"/cases/{case}")).json()["files"] == []
    assert not any((config.CASES_DIR / str(case) / "uploads").glob("*"))


async def _sse_raw(client, path, headers=None):
    async with client.stream("GET", path, headers=headers or {}) as resp:
        if resp.status_code != 200:
            return resp.status_code, []
        return 200, [json.loads(line[6:]) async for line in resp.aiter_lines() if line.startswith("data: ")]


async def test_sse_resumes_from_last_event_id(client, store, pdf_factory):
    case = await _case(client)
    await _upload(client, case, pdf_factory(["alpha"]))
    turn = (await client.post(f"/cases/{case}/turns", data={"text": "alpha?"})).json()["turn_id"]
    await _sse(client, turn)
    status, events = await _sse_raw(client, f"/turns/{turn}/events", {"Last-Event-ID": "5"})
    assert status == 200 and events[0]["seq"] == 6


async def test_sse_unknown_turn_is_404(client):
    status, _ = await _sse_raw(client, "/turns/999/events")
    assert status == 404


async def test_sse_finishes_interrupted_turn(client, store, pdf_factory):
    case = await _case(client)
    turn = store.add_turn(case, "q", None)  # a turn whose task died (e.g. server restart) after one method finished
    store.append_event(turn, {"type": "done", "method": "text", "total_ms": 1, "tokens": {"in": 0, "out": 0}, "llm_calls": 0})
    status, events = await _sse_raw(client, f"/turns/{turn}/events")
    assert status == 200
    assert sorted(e["method"] for e in events if e["type"] == "done") == ["image", "mix", "text"]
    assert {e["method"] for e in events if e["type"] == "error"} == {"image", "mix"}


async def test_corrupt_pdf_is_400_without_file_row(client):
    case = await _case(client)
    resp = await client.post(f"/cases/{case}/files", files={"file": ("bad.pdf", b"%PDF-1.4 garbage", "application/pdf")})
    assert (resp.status_code, resp.json()["detail"]) == (400, "could not read PDF")
    assert (await client.get(f"/cases/{case}")).json()["files"] == []
    assert not any((config.CASES_DIR / str(case) / "uploads").glob("*"))


async def test_delete_file_removes_its_upload(client, pdf_factory):
    case = await _case(client)
    file_id = (await _upload(client, case, pdf_factory(["alpha"]))).json()["file_id"]
    assert (await client.delete(f"/cases/{case}/files/{file_id}")).status_code == 200
    assert not any((config.CASES_DIR / str(case) / "uploads").glob("*"))


async def test_ask_while_ingesting_is_409(client, pdf_factory, monkeypatch):
    case = await _case(client)
    await _upload(client, case, pdf_factory(["alpha"]))
    release = threading.Event()
    real = app_module.ingest_pdf

    def slow_ingest(*args):
        release.wait(5)
        return real(*args)

    monkeypatch.setattr(app_module, "ingest_pdf", slow_ingest)
    upload = asyncio.create_task(_upload(client, case, pdf_factory(["bravo"], name="second.pdf")))
    await asyncio.sleep(0.3)
    resp = await client.post(f"/cases/{case}/turns", data={"text": "alpha?"})
    release.set()
    await upload
    assert (resp.status_code, resp.json()["detail"]) == (409, "case has no indexed pages yet")
