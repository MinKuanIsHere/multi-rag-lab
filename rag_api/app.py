"""HTTP + SSE API. A turn runs as a background task writing to the store; SSE and history only read the store."""
import asyncio
import io
import json
import shutil
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from eval import overview as overview_page

from . import config, index
from .export import WEB_DIR, case_detail
from .models import model_specs
from .ingest import TooManyPages, UnreadablePdf, check_pdf, ingest_pdf, ingest_url
from .pipelines import METHODS, Query, run_turn
from .store import Store

SSE_POLL_S = 0.1


EVAL_DIR = config.DATA_DIR / "eval"
NEW_CHAT = "New chat"
TITLE_CHARS = 60


class NewCase(BaseModel):
    title: str = NEW_CHAT
    source: str = "ui"


def _case_dir(case_id: int) -> Path:
    return config.CASES_DIR / str(case_id)


def _check_query_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        size = img.size
    except Exception:
        raise HTTPException(400, "invalid image")
    if size[0] * size[1] > config.MAX_QUERY_PIXELS:
        raise HTTPException(400, "image too large")
    try:
        return img.convert("RGB")
    except Exception:
        raise HTTPException(400, "invalid image")


def create_app(store: Store | None = None, gateway=None) -> FastAPI:
    app = FastAPI(title="multi-rag-lab")
    app.state.store = store or Store(config.DB_PATH)
    if gateway is None:
        from .gateway import Gateway
        gateway = Gateway.default()
    app.state.gateway = gateway
    running: dict[int, asyncio.Task] = {}  # turn_id -> task; also keeps background turns from being garbage-collected
    ingesting: dict[int, int] = {}  # case_id -> uploads in progress; questions wait until the index is rebuilt
    ingest_tasks: set[asyncio.Task] = set()
    # One index build at a time per case: each build snapshots the case's pages when it starts, so a build that
    # began earlier must not finish after (and overwrite) one that saw more pages.
    index_locks: dict[int, asyncio.Lock] = {}

    async def rebuild_index(case_id: int, on_progress=None, steps: dict | None = None) -> None:
        async with index_locks.setdefault(case_id, asyncio.Lock()):
            await index.build_case_index(app.state.store, app.state.gateway, case_id, on_progress=on_progress,
                                         steps=steps)

    for row in app.state.store.mark_interrupted_ingests():  # a restart killed any ingest that was running
        shutil.rmtree(_case_dir(row["case_id"]) / "files" / str(row["id"]), ignore_errors=True)

    def get_case_or_404(case_id: int) -> dict:
        case = app.state.store.get_case(case_id)
        if case is None:
            raise HTTPException(404, "case not found")
        return case

    @app.post("/cases")
    def create_case(body: NewCase):
        return {"id": app.state.store.create_case(body.title, body.source)}

    @app.get("/cases")
    def list_cases():
        return app.state.store.list_cases()

    @app.get("/cases/{case_id}")
    def get_case(case_id: int):
        get_case_or_404(case_id)
        return case_detail(app.state.store, case_id, EVAL_DIR)

    @app.get("/overview")
    def overview():
        return HTMLResponse(overview_page.from_dir(EVAL_DIR, config.DB_PATH, model_specs()))

    @app.get("/report")
    def report_en():
        return _report("report.html")

    @app.get("/report.zh-TW")
    def report_zh():
        return _report("report.zh-TW.html")

    def _report(name: str):
        path = EVAL_DIR / name
        if not path.exists():
            raise HTTPException(404, "no report yet")
        return HTMLResponse(path.read_text())

    @app.get("/turns/{turn_id}/query.jpg")
    def query_image(turn_id: int):
        turn = app.state.store.get_turn(turn_id)
        if not turn or not turn["query_image_path"]:
            raise HTTPException(404, "no query image")
        return FileResponse(turn["query_image_path"], media_type="image/png")

    @app.delete("/cases/{case_id}")
    def delete_case(case_id: int):
        get_case_or_404(case_id)
        app.state.store.delete_case(case_id)
        shutil.rmtree(_case_dir(case_id), ignore_errors=True)
        return {"ok": True}

    async def ingest_in_background(case_id: int, file_id: int, kind: str, source: str) -> None:
        s, t0, steps = app.state.store, time.perf_counter(), {}
        progress = lambda text: s.set_file_progress(file_id, text)  # noqa: E731
        try:
            if kind == "pdf":
                await asyncio.to_thread(ingest_pdf, s, case_id, file_id, Path(source), on_progress=progress,
                                        steps=steps)
            else:
                await asyncio.to_thread(ingest_url, s, case_id, file_id, source, on_progress=progress)
            await rebuild_index(case_id, on_progress=progress, steps=steps)
            pages = sum(1 for p in s.list_pages(case_id) if p["file_id"] == file_id)
            s.set_file_ready(file_id, pages, round((time.perf_counter() - t0) * 1000), steps)
        except Exception as e:  # the file stays listed as failed until the user deletes it
            s.delete_pages_of_file(file_id)
            shutil.rmtree(_case_dir(case_id) / "files" / str(file_id), ignore_errors=True)
            s.set_file_failed(file_id, str(e) or type(e).__name__)
        finally:
            ingesting[case_id] -= 1

    @app.post("/cases/{case_id}/files", status_code=202)
    async def upload(case_id: int, file: UploadFile | None = File(None), url: str | None = Form(None)):
        s = app.state.store
        case = get_case_or_404(case_id)
        if (file is None) == (url is None):
            raise HTTPException(400, "send exactly one of file or url")
        if url:
            if not url.startswith(("http://", "https://")):
                raise HTTPException(400, "url must start with http:// or https://")
            name, kind, source, size = url, "url", url, None
        else:
            name = Path(file.filename or "upload").name
            suffix = name.lower().rsplit(".", 1)[-1]
            if suffix not in ("pdf", "html", "htm"):
                raise HTTPException(400, "only .pdf, .html and .htm files are supported")
            saved = _case_dir(case_id) / "uploads" / f"{uuid.uuid4().hex}-{name}"
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(await file.read())
            kind, size = ("pdf" if suffix == "pdf" else "html"), saved.stat().st_size
            # pixelshot takes a plain path for local files; it mangles file:// URLs into a relative path.
            source = str(saved.resolve())
            if kind == "pdf":
                try:
                    check_pdf(saved)  # reject unreadable or too-long PDFs now, before anything is recorded
                except (UnreadablePdf, TooManyPages) as e:
                    saved.unlink(missing_ok=True)
                    raise HTTPException(413, str(e)) if isinstance(e, TooManyPages) else \
                        HTTPException(400, "could not read PDF")
        file_id = s.add_file(case_id, name, kind, source, size)
        if case["title"] == NEW_CHAT and not s.list_turns(case_id):
            s.set_case_title(case_id, name[:TITLE_CHARS])
        ingesting[case_id] = ingesting.get(case_id, 0) + 1
        task = asyncio.create_task(ingest_in_background(case_id, file_id, kind, source))
        ingest_tasks.add(task)
        task.add_done_callback(ingest_tasks.discard)
        return {"file_id": file_id}

    @app.get("/cases/{case_id}/files")
    def list_files(case_id: int):
        get_case_or_404(case_id)
        return app.state.store.list_files(case_id)

    @app.delete("/cases/{case_id}/files/{file_id}")
    async def delete_file(case_id: int, file_id: int):
        s = app.state.store
        row = next((f for f in s.list_files(case_id) if f["id"] == file_id), None)
        if row is None:
            raise HTTPException(404, "file not found")
        s.delete_file(file_id)
        shutil.rmtree(_case_dir(case_id) / "files" / str(file_id), ignore_errors=True)
        uploads = (_case_dir(case_id) / "uploads").resolve()
        if uploads in Path(row["origin"]).resolve().parents:
            Path(row["origin"]).unlink(missing_ok=True)
        await rebuild_index(case_id)
        return {"ok": True}

    @app.post("/cases/{case_id}/turns")
    async def ask(case_id: int, text: str | None = Form(None), image: UploadFile | None = File(None)):
        s = app.state.store
        case = get_case_or_404(case_id)
        text = (text or "").strip() or None
        if text is None and image is None:
            raise HTTPException(400, "send text, an image, or both")
        if case["title"] == NEW_CHAT:
            s.set_case_title(case_id, (text or "Image search")[:TITLE_CHARS])
        if ingesting.get(case_id) or not s.list_pages(case_id) or not (_case_dir(case_id) / "image.faiss").exists():
            raise HTTPException(409, "case has no indexed pages yet")
        image_path = None
        if image is not None:
            img = _check_query_image(await image.read())
            image_path = _case_dir(case_id) / "queries" / f"{uuid.uuid4().hex}.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(image_path, "PNG")
        turn_id = s.add_turn(case_id, text, str(image_path) if image_path else None)
        task = asyncio.create_task(run_turn(s, app.state.gateway, case_id, turn_id, Query(text, image_path)))
        running[turn_id] = task
        task.add_done_callback(lambda _: running.pop(turn_id, None))
        return {"turn_id": turn_id}

    def finish_interrupted(turn_id: int) -> None:
        """A turn with no running task (server restart, crash) gets error + done for each unfinished method."""
        s = app.state.store
        finished = {e["method"] for e in s.events_after(turn_id, 0) if e["type"] == "done"}
        for m in METHODS:
            if m not in finished:
                s.append_event(turn_id, {"type": "error", "method": m, "step": None,
                                         "message": "interrupted: the server stopped before this answer finished"})
                s.append_event(turn_id, {"type": "done", "method": m, "total_ms": 0,
                                         "tokens": {"in": 0, "out": 0}, "llm_calls": 0})

    @app.get("/turns/{turn_id}/events")
    async def events(turn_id: int, request: Request, after: int = 0):
        s = app.state.store
        if s.get_turn(turn_id) is None:
            raise HTTPException(404, "turn not found")
        # EventSource reconnects with Last-Event-ID; resume there instead of replaying the whole turn.
        after = max(after, int(request.headers.get("last-event-id") or 0))

        async def stream():
            seq, done = after, sum(e["type"] == "done" for e in s.events_after(turn_id, 0) if e["seq"] <= after)
            while done < len(METHODS):
                new = s.events_after(turn_id, seq)
                for e in new:
                    seq, done = e["seq"], done + (e["type"] == "done")
                    yield f"id: {e['seq']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"
                if done >= len(METHODS):
                    break
                if not new and turn_id not in running:
                    if s.get_turn(turn_id) is None:  # case deleted mid-turn
                        break
                    finish_interrupted(turn_id)
                    continue
                await asyncio.sleep(SSE_POLL_S)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/cases/{case_id}/pages/{page_id}.jpg")
    def page_image(case_id: int, page_id: int):
        page = next((p for p in app.state.store.list_pages(case_id) if p["id"] == page_id), None)
        if page is None:
            raise HTTPException(404, "page not found")
        return FileResponse(page["image_path"], media_type="image/jpeg")

    @app.get("/")
    def home():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR, check_dir=False), name="static")
    return app


def __getattr__(name: str):
    # `uvicorn rag_api.app:app` builds the real app lazily, so importing this module in tests touches no data dir.
    if name == "app":
        return create_app()
    raise AttributeError(name)
