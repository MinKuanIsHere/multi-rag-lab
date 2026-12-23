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


class _Done:
    """Stands in for the upload response once background ingest has finished."""

    def __init__(self, row):
        self.status_code, self._row = 200, {**row, "file_id": row["id"]}

    def json(self):
        return self._row


async def _wait_file(client, case, file_id, timeout=20.0):
    for _ in range(int(timeout / 0.05)):
        row = next(f for f in (await client.get(f"/cases/{case}/files")).json() if f["id"] == file_id)
        if row["status"] != "ingesting":
            return row
        await asyncio.sleep(0.05)
    raise AssertionError("ingest did not finish")


async def _upload(client, case, pdf):
    """Upload and, when accepted (202), wait for the background ingest to finish."""
    resp = await client.post(f"/cases/{case}/files", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
    if resp.status_code != 202:
        return resp
    return _Done(await _wait_file(client, case, resp.json()["file_id"]))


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
    assert resp.status_code == 202
    row = await _wait_file(client, case, resp.json()["file_id"], timeout=60)
    assert row["status"] == "ready" and row["pages"] >= 1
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

    def slow_ingest(*args, **kwargs):
        release.wait(5)
        return real(*args, **kwargs)

    monkeypatch.setattr(app_module, "ingest_pdf", slow_ingest)
    upload = asyncio.create_task(_upload(client, case, pdf_factory(["bravo"], name="second.pdf")))
    await asyncio.sleep(0.3)
    resp = await client.post(f"/cases/{case}/turns", data={"text": "alpha?"})
    release.set()
    await upload
    assert (resp.status_code, resp.json()["detail"]) == (409, "case has no indexed pages yet")


async def _post_pdf(client, case, pdf, name=None):
    return await client.post(f"/cases/{case}/files", files={"file": (name or pdf.name, pdf.read_bytes(), "application/pdf")})


async def test_upload_returns_202_then_ready(client, pdf_factory):
    case = await _case(client)
    pdf = pdf_factory(["alpha", "bravo"])
    resp = await _post_pdf(client, case, pdf)
    assert resp.status_code == 202
    row = await _wait_file(client, case, resp.json()["file_id"])
    assert (row["status"], row["pages"], row["size_bytes"], row["progress"]) == ("ready", 2, len(pdf.read_bytes()), None)
    steps = json.loads(row["ingest_steps"])  # offline cost per step, for the report
    assert {"render_ms", "text_ms", "text_index_ms", "image_index_ms", "text_index_tokens", "image_index_tokens",
            "text_index_calls", "image_index_calls"} <= set(steps)


async def test_progress_is_reported(client, pdf_factory, monkeypatch):
    case = await _case(client)
    release, real = threading.Event(), app_module.ingest_pdf

    def slow(store, case_id, file_id, path, on_progress=None, steps=None):
        on_progress("text 1/2")
        release.wait(5)
        return real(store, case_id, file_id, path, on_progress=on_progress, steps=steps)

    monkeypatch.setattr(app_module, "ingest_pdf", slow)
    file_id = (await _post_pdf(client, case, pdf_factory(["alpha", "bravo"]))).json()["file_id"]
    for _ in range(100):
        row = next(f for f in (await client.get(f"/cases/{case}/files")).json() if f["id"] == file_id)
        if row["progress"] == "text 1/2":
            break
        await asyncio.sleep(0.05)
    assert row["progress"] == "text 1/2" and row["status"] == "ingesting"
    release.set()
    assert (await _wait_file(client, case, file_id))["status"] == "ready"


async def test_two_uploads_both_ready_and_409_meanwhile(client, pdf_factory, monkeypatch):
    case = await _case(client)
    release, real = threading.Event(), app_module.ingest_pdf

    def slow(*args, **kwargs):
        release.wait(5)
        return real(*args, **kwargs)

    monkeypatch.setattr(app_module, "ingest_pdf", slow)
    ids = [(await _post_pdf(client, case, pdf_factory(["alpha"], name=n))).json()["file_id"] for n in ("a.pdf", "b.pdf")]
    assert len((await client.get(f"/cases/{case}/files")).json()) == 2
    blocked = await client.post(f"/cases/{case}/turns", data={"text": "alpha?"})
    assert (blocked.status_code, blocked.json()["detail"]) == (409, "case has no indexed pages yet")
    release.set()
    assert [(await _wait_file(client, case, i))["status"] for i in ids] == ["ready", "ready"]


async def test_render_failure_marks_file_failed(client, store, pdf_factory, monkeypatch):
    case = await _case(client)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(app_module, "ingest_pdf", boom)
    file_id = (await _post_pdf(client, case, pdf_factory(["alpha"]))).json()["file_id"]
    row = await _wait_file(client, case, file_id)
    assert row["status"] == "failed" and "boom" in row["error"]
    assert store.list_pages(case) == []
    assert (await client.delete(f"/cases/{case}/files/{file_id}")).status_code == 200
    assert (await client.get(f"/cases/{case}/files")).json() == []


async def test_interrupted_ingest_marked_failed_on_startup(store):
    case = store.create_case("c")
    file_id = store.add_file(case, "x.pdf", "pdf", "upload")
    create_app(store=store, gateway=FakeGateway())
    row = store.list_files(case)[0]
    assert (row["id"], row["status"], row["error"]) == (file_id, "failed", "interrupted")


async def test_session_title_from_first_file(client, pdf_factory):
    case = (await client.post("/cases", json={})).json()["id"]
    assert (await client.get(f"/cases/{case}")).json()["case"]["title"] == "New chat"
    await _upload(client, case, pdf_factory(["alpha"]))
    assert (await client.get(f"/cases/{case}")).json()["case"]["title"] == "doc.pdf"


async def test_session_title_from_first_question(client, store, pdf_factory):
    case = (await client.post("/cases", json={})).json()["id"]
    await _upload(client, case, pdf_factory(["alpha"]))
    store.set_case_title(case, "New chat")  # as if the upload had not named it
    long_q = "What does the architecture diagram on page two show about the indexing stage?"
    turn = (await client.post(f"/cases/{case}/turns", data={"text": long_q})).json()["turn_id"]
    await _sse(client, turn)
    assert (await client.get(f"/cases/{case}")).json()["case"]["title"] == long_q[:60]


async def test_overview_endpoint(client, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "EVAL_DIR", tmp_path)  # no evaluation files yet
    res = await client.get("/overview")
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/html")
    assert "How to use this page" in res.text and "No evaluation results yet" in res.text


async def test_report_endpoints(client, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "EVAL_DIR", tmp_path)
    missing = await client.get("/report")
    assert (missing.status_code, missing.json()["detail"]) == (404, "no report yet")
    (tmp_path / "report.html").write_text("<html>en</html>")
    (tmp_path / "report.zh-TW.html").write_text("<html>zh</html>")
    assert (await client.get("/report")).text == "<html>en</html>"
    assert (await client.get("/report.zh-TW")).text == "<html>zh</html>"


async def test_concurrent_ingests_index_every_page(store, pdf_factory):
    """A slow index build that started first must not overwrite a later build that saw more pages."""
    gw = FakeGateway()
    first_build = asyncio.Event()
    real_embed = gw.embed_multimodal

    async def slow_first_embed(items, *, tags):
        if not first_build.is_set():
            first_build.set()
            await asyncio.sleep(0.6)
        return await real_embed(items, tags=tags)

    gw.embed_multimodal = slow_first_embed
    app = create_app(store=store, gateway=gw)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        case = await _case(c)
        a = (await _post_pdf(c, case, pdf_factory(["alpha"] * 2, name="a.pdf"))).json()["file_id"]
        await asyncio.wait_for(first_build.wait(), 10)
        b = (await _post_pdf(c, case, pdf_factory(["bravo"] * 2, name="b.pdf"))).json()["file_id"]
        assert [(await _wait_file(c, case, f))["status"] for f in (a, b)] == ["ready", "ready"]
    import numpy as np
    indexed = set(np.load(config.CASES_DIR / str(case) / "image_ids.npy").tolist())
    assert indexed == {p["id"] for p in store.list_pages(case)}


async def test_interrupted_ingest_pages_removed_on_startup(store):
    case = store.create_case("c")
    file_id = store.add_file(case, "x.pdf", "pdf", "upload")
    store.add_page(case, file_id, 1, "/nonexistent.jpg", "partial")
    leftovers = config.CASES_DIR / str(case) / "files" / str(file_id)
    leftovers.mkdir(parents=True)
    create_app(store=store, gateway=FakeGateway())
    assert store.list_pages(case) == []
    assert not leftovers.exists()


async def test_eval_annotations_attached_round_one_only(client, store, tmp_path, monkeypatch):
    case = (await client.post("/cases", json={"title": "eval-doc", "source": "eval"})).json()["id"]
    t1, t2 = store.add_turn(case, "q?", None), store.add_turn(case, "q?", None)
    live_case = await _case(client, "mine")
    live_turn = store.add_turn(live_case, "hi", None)
    (tmp_path / "goldset.jsonl").write_text(json.dumps(
        {"id": "g01", "input_type": "text", "doc_id": "d.pdf", "question": "q?", "gold_pages": [2], "answer": "42"}) + "\n")
    rows = [{"round": r, "id": "g01", "method": m, "turn_id": t, "case_id": case, "ranked_page_nos": [4, 2],
             "score": 0.5, "pred": "42"} for r, t in ((1, t1), (2, t2)) for m in ("text", "image", "mix")]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(app_module, "EVAL_DIR", tmp_path)

    detail = (await client.get(f"/cases/{case}")).json()
    assert [t["turn"]["id"] for t in detail["turns"]] == [t1]
    ev = detail["turns"][0]["turn"]["eval"]
    assert ev["gold_pages"] == [2] and ev["reference"] == "42"
    assert ev["methods"]["text"] == {"rank": 2, "score": 0.5, "pred": "42", "retrieval_rank": None}  # v3 rows: no stages
    live = (await client.get(f"/cases/{live_case}")).json()
    assert [t["turn"]["id"] for t in live["turns"]] == [live_turn] and "eval" not in live["turns"][0]["turn"]
