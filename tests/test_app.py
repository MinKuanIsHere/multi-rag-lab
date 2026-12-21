import asyncio
import io
import json

import httpx
import pytest
from PIL import Image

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
