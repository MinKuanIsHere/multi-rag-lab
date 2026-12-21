# multi-rag-lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A self-hosted web platform that answers questions over uploaded PDFs/HTML/URLs with text RAG, image RAG and mixed RAG side by side, streams every step, and evaluates the three on a small MMLongBench-Doc goldset into `report.html`.

**Architecture:** One Python service (`rag_api`) holds all logic: ingest, per-case FAISS indices, three fixed pipelines, SQLite event log, HTTP+SSE for the browser and eval script, MCP for agents. All model calls go through a LiteLLM proxy (with Postgres for its UI). A turn runs as a background task that appends events to SQLite; SSE and history replay both read that log, and the static HTML export inlines it.

**Tech Stack:** Python 3.12, FastAPI, OpenAI Python SDK (pointed at LiteLLM), faiss-cpu, numpy, Pillow, `pixelrag[pdf]` (render), poppler-utils (`pdftotext`, `pdfimages`), `mcp` (FastMCP), pytest + pytest-asyncio + fpdf2 (tests), LiteLLM proxy + Postgres, docker compose. Frontend: plain HTML/JS/CSS, no build step.

**Spec:** [README.md](../../../README.md) — read it first; section numbers below (§3.2 etc.) refer to it.

## Global Constraints

- Never write the LLM API provider's name in any file, comment or commit. Env vars: `LLM_API_BASE`, `LLM_API_KEY`, `OPENROUTER_API_KEY`, `LITELLM_MASTER_KEY`.
- Agents must not read or print `.env`. Live calls run only inside containers (`docker compose run …`), which load `.env` via `env_file`.
- Models (spec §8): generation `Qwen4-35B-A3B` (thinking off via `chat_template_kwargs: {"enable_thinking": false}`), judge `gpt-oss-120b`, text embedding `bge-m3`, image embedding OpenRouter `mongodb/voyage-multimodal-3.5`.
- LiteLLM aliases used by code: `gen`, `judge`, `text-embed`, `img-embed`. Code never names upstream models.
- Fairness (spec §3.2): all three methods use the same `gen` model, the same prompt template, `CONTEXT_K = 3`, `temperature = 0`, the same ingest output. Retrieval returns `RETRIEVE_N = 5` ranked pages (for Hit@5/MRR); generation uses the first 3.
- PDF render: PixelRAG `render_pdf(path, out_dir, dpi=200)` — one image per page. PDF text: `pdftotext -f N -l N -layout`. Vector index: `faiss.IndexFlatIP` on L2-normalised vectors.
- Every model call carries LiteLLM metadata tags `method:<text|image|mix|none>`, `stage:<step>`, `case:<id>`.
- Dataset PDFs and page images (CC BY-NC 4.0) never enter git: `data/` and `exports/` are git-ignored.
- `MAX_PAGES = 60` per uploaded file (plan decision: keeps ingest under a few minutes); larger files are rejected with HTTP 413 and the message `PDF has N pages; the limit is 60`.
- Commits end with the trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Scanned PDF with no text layer** → text method yields no chunks; its column must show the result `no text found in this document` (an `error` event for `text` only), image and mix still answer. Test in Task 5.
2. **Question sent while a case has no files, or while ingest is still running** → `POST /turns` returns 409 `case has no indexed pages yet`; nothing is half-written. Test in Task 6.
3. **Browser closed or refreshed mid-answer** → the turn keeps running and is fully stored; reopening the case replays it to the end. Test in Task 6.
4. **Query image that is not an image, or is huge** → 400 `invalid image` (Pillow fails to open) or 400 `image too large` (> 25 MP). Test in Task 6.
5. **Uploading a PDF over the page limit** → 413 with the exact message above, no partial case data left. Test in Task 3.

---

## File Structure

```
rag_api/
  config.py       # constants + env (aliases, K values, paths, limits)
  store.py        # SQLite: cases, files, pages, chunks, turns, events, results
  gateway.py      # all model calls (chat stream, chat, embed text, embed images) via LiteLLM
  ingest.py       # PDF/HTML/URL -> page images + page text + chunks
  index.py        # per-case FAISS build/load/search (text chunks, page images)
  pipelines.py    # run_turn(): text / image / mix pipelines, RRF, event emission
  app.py          # FastAPI: REST + SSE + static web + export
  export.py       # single-file HTML export of a case
  mcp_server.py   # FastMCP tools over the same core
  smoke.py        # live checks run inside docker (not a pytest)
web/
  index.html  app.js  style.css   # render(events) shared by live + offline
eval/
  goldset.py      # download MMLongBench, select questions, make image queries
  mmlb_score.py   # port of MMLongBench-Doc eval_score rules (Apache-2.0, attributed)
  run_eval.py     # drives rag_api over HTTP, writes data/eval/results.jsonl
  report.py       # results.jsonl -> report.html
tests/            # pytest, mirrors module names; fixtures in tests/conftest.py
litellm/config.yaml
Dockerfile  docker-compose.yml  pyproject.toml
```

---

### Task 1: Scaffold, container and SQLite store

**Files:**
- Create: `pyproject.toml`, `Dockerfile`, `docker-compose.yml` (service `rag-api` only), `rag_api/__init__.py`, `rag_api/config.py`, `rag_api/store.py`, `tests/conftest.py`, `tests/test_store.py`
- Modify: `.gitignore` (add `exports/`)

**Interfaces:**
- Produces (`store.py`, all sync, one `sqlite3` connection per `Store`, `PRAGMA foreign_keys=ON`):
  - `Store(db_path: Path)`; `create_case(title: str, source: str = "ui") -> int`; `list_cases() -> list[dict]` newest first; `get_case(case_id) -> dict | None`; `delete_case(case_id) -> None` (rows cascade; caller deletes `data/cases/<id>/`).
  - `add_file(case_id, name, kind: str, origin: str) -> int`; `set_file_ingested(file_id, pages: int, ingest_ms: int)`; `list_files(case_id) -> list[dict]`; `delete_file(file_id)`.
  - `add_page(case_id, file_id, page_no: int, image_path: str, text: str) -> int`; `list_pages(case_id) -> list[dict]` (keys `id, file_id, page_no, image_path, text`).
  - `add_chunks(case_id, page_id, texts: list[str]) -> list[int]`; `list_chunks(case_id) -> list[dict]` (`id, page_id, text`).
  - `add_turn(case_id, query_text: str | None, query_image_path: str | None) -> int`; `list_turns(case_id)`.
  - `append_event(turn_id, event: dict) -> int` (stores `seq`, `t_ms` since turn start, JSON); `events_after(turn_id, seq: int) -> list[dict]`.
  - `save_result(turn_id, method, answer, retrieved_pages: list[dict], tokens_in, tokens_out, total_ms, error: str | None)`; `list_results(case_id) -> list[dict]`.
- Produces (`config.py`): `DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))`, `DB_PATH = DATA_DIR / "rag.db"`, `CASES_DIR = DATA_DIR / "cases"`, `GATEWAY_URL` (default `http://litellm:4000`), `GATEWAY_KEY` (= `LITELLM_MASTER_KEY`), `CONTEXT_K = 3`, `RETRIEVE_N = 5`, `RRF_K = 60`, `CHUNK_CHARS = 800`, `CHUNK_OVERLAP = 100`, `MAX_PAGES = 60`, `MAX_QUERY_PIXELS = 25_000_000`, `RENDER_DPI = 200`.

- [ ] **Step 1:** `git init`, keep existing `.gitignore`, add `exports/`. `pyproject.toml` with the Tech Stack deps (runtime) and `[project.optional-dependencies] dev = [pytest, pytest-asyncio, fpdf2, httpx]`, `requires-python = ">=3.12"`.
- [ ] **Step 2:** `Dockerfile`: `python:3.12-slim`, `apt-get install -y poppler-utils`, `pip install -e .[dev]`, `pixelshot` browser install per PixelRAG README (`pixelshot --help` must run). `docker-compose.yml` service `rag-api`: build `.`, `env_file: .env`, volume `./data:/app/data`, `./:/app` for dev, port `8000:8000`, command `uvicorn rag_api.app:app --host 0.0.0.0 --port 8000`.
- [ ] **Step 3: Write failing tests** in `tests/test_store.py`:
  - `test_cases_listed_newest_first`: create "a", "b" → `[c["title"] for c in list_cases()] == ["b", "a"]`.
  - `test_delete_case_cascades`: case with file, page, chunk, turn, event → after `delete_case`, `list_pages`, `list_chunks`, `list_turns` for it are `[]`.
  - `test_events_after_returns_in_order`: append 3 events → `events_after(t, 1)` returns seq 2 and 3 with their payloads.
  - `test_survives_reopen`: create case, new `Store(same_path)` → case still listed (acceptance criterion 6).
- [ ] **Step 4:** Run `docker compose run --rm rag-api pytest tests/test_store.py -v` → FAIL (module missing).
- [ ] **Step 5:** Implement `config.py`, `store.py` (schema per spec §4 plus `chunks(id, case_id, page_id, text)` and `events(turn_id, seq, t_ms, json)`).
- [ ] **Step 6:** Same command → PASS.
- [ ] **Step 7:** Commit `feat: scaffold rag_api with SQLite store and container`.

### Task 2: Model gateway, LiteLLM and live smoke check

Risk-first: proves Qwen4 reads images with thinking off, voyage accepts text+image in one `content`, and LiteLLM tags show in its UI — before anything depends on them.

**Files:**
- Create: `rag_api/gateway.py`, `rag_api/smoke.py`, `litellm/config.yaml`, `tests/test_gateway.py`
- Modify: `docker-compose.yml` (add `litellm`, `postgres`), `env.sample` (add `LITELLM_MASTER_KEY=` with comment "any long random string starting with sk-")

**Interfaces:**
- Produces (`gateway.py`):
  - `@dataclass Usage(tokens_in: int = 0, tokens_out: int = 0, calls: int = 0)` with `__add__`.
  - `class Gateway(client: openai.AsyncOpenAI)`; `Gateway.default() -> Gateway` builds the client from `GATEWAY_URL`/`GATEWAY_KEY`.
  - `async chat_stream(messages: list[dict], *, alias: str, tags: Tags) -> AsyncIterator[str | Usage]` — yields text deltas, then one final `Usage`.
  - `async chat(messages, *, alias, tags) -> tuple[str, Usage]`.
  - `async embed_text(texts: list[str], *, tags) -> tuple[np.ndarray, Usage]` (alias `text-embed`, rows L2-normalised, float32).
  - `async embed_multimodal(items: list[list[dict]], *, tags) -> tuple[np.ndarray, Usage]` (alias `img-embed`; each item is a `content` list of `{"type":"text"}` / `{"type":"image_url"}` parts; sent as `input=[{"content": item} ...]`).
  - `Tags = dict` with keys `method`, `stage`, `case`; sent as `extra_body={"metadata": {"tags": ["method:…","stage:…","case:…"]}}`.
  - Every `gen` call also sends `temperature=0` and `extra_body["chat_template_kwargs"] = {"enable_thinking": False}`.
- `image_data_url(path: Path, max_width: int = 1024) -> str` helper (JPEG, resized keeping ratio) — used by pipelines and smoke.

- [ ] **Step 1: Write failing tests** in `tests/test_gateway.py` using a fake `AsyncOpenAI` (records kwargs, returns canned responses/stream chunks):
  - `test_gen_call_sends_tags_temperature_and_thinking_off`: `chat(..., alias="gen", tags={"method":"image","stage":"generate","case":7})` → recorded kwargs have `model == "gen"`, `temperature == 0`, `extra_body["chat_template_kwargs"] == {"enable_thinking": False}`, `extra_body["metadata"]["tags"] == ["method:image","stage:generate","case:7"]`.
  - `test_chat_stream_yields_deltas_then_usage`: fake stream `"第2", "頁"` with final usage 10/2 → collected `["第2", "頁", Usage(10, 2, 1)]`.
  - `test_embed_multimodal_wraps_items_in_content`: one item `[{"type":"image_url",…}]` → recorded `input == [{"content": [{"type":"image_url",…}]}]`; returned rows have norm 1.
- [ ] **Step 2:** Run `docker compose run --rm rag-api pytest tests/test_gateway.py -v` → FAIL.
- [ ] **Step 3:** Implement `gateway.py`. Request stream usage with `stream_options={"include_usage": True}`.
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5:** `litellm/config.yaml`: `gen` → `openai/Qwen4-35B-A3B`, `judge` → `openai/gpt-oss-120b`, `text-embed` → `openai/bge-m3`, all with `api_base: os.environ/LLM_API_BASE`, `api_key: os.environ/LLM_API_KEY`; `img-embed` → `openrouter/mongodb/voyage-multimodal-3.5` with `api_key: os.environ/OPENROUTER_API_KEY`. `general_settings.database_url` → postgres service; `store_prompts_in_spend_logs: true`. Compose: `litellm` (official image, `env_file: .env`, port `4000:4000`, mounts config), `postgres:16` with a named volume; `rag-api` `depends_on: litellm`.
- [ ] **Step 6:** `rag_api/smoke.py` (`python -m rag_api.smoke`) prints PASS/FAIL per check, exit code 1 on any FAIL:
  1. `gen` answers "What color is this image? One word." about a red square with content containing `red` (case-insensitive) and no reasoning text.
  2. `img-embed` with `[{"type":"text","text":"find this figure"},{"type":"image_url",…red}]` returns a 1024-dim vector; red-square-with-text is closer to text "a solid red square" than to "a solid blue square".
  3. `judge` returns non-empty text; `text-embed` returns 1024 dims.
- [ ] **Step 7:** Run `docker compose up -d litellm postgres && docker compose run --rm rag-api python -m rag_api.smoke` → all PASS. If check 2 fails only through LiteLLM, set `IMG_EMBED_DIRECT=1` path: `Gateway` uses a second `AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)` for `embed_multimodal` (model `mongodb/voyage-multimodal-3.5`); record this in README §10 risk row. If check 1 fails, stop and report to the user (generation model is a user decision).
- [ ] **Step 8:** Manual: open `http://localhost:4000/ui`, filter spend logs by tag `stage:generate` → the smoke calls appear with tokens and latency (acceptance 10). Note the result in the commit message.
- [ ] **Step 9:** Commit `feat: model gateway via LiteLLM with live smoke check`.

### Task 3: Ingest

**Files:**
- Create: `rag_api/ingest.py`, `tests/test_ingest.py`, fixtures in `tests/conftest.py` (`make_pdf(tmp_path, pages: list[str], image_on_page: int | None = None) -> Path` using fpdf2; `blank_pdf` with an image and no text)

**Interfaces:**
- Consumes: `Store` (Task 1), `config` constants.
- Produces:
  - `class TooManyPages(Exception)` with `.pages`.
  - `def ingest_pdf(store, case_id: int, file_id: int, pdf_path: Path) -> list[int]` — renders via `pixelrag_render.backends.pdf.render_pdf(pdf_path, out, dpi=RENDER_DPI)` into `CASES_DIR/<case>/files/<file>/`, reads page images in page order from the returned tile dir, extracts text per page with `pdftotext -f N -l N -layout`, writes pages and chunks to the store, returns page ids. Raises `TooManyPages` before rendering if `pdfinfo` reports > `MAX_PAGES`.
  - `def ingest_url(store, case_id, file_id, url: str) -> list[int]` — runs `pixelshot <url> --output <dir> --extract-text`; each tile becomes a page (`page_no` = tile index + 1); the whole extracted text is chunked once and attached to page 1 (spec §3.1: HTML text cannot map to tiles). Local `.html` uploads are passed as `file://` URLs.
  - `def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]` — never returns empty strings; splits on whitespace boundaries when possible.

- [ ] **Step 1: Write failing tests:**
  - `test_pdf_pages_and_text_align`: 3-page PDF with texts "alpha", "bravo", "charlie" → 3 pages, `page_no` 1..3, page 2 text contains "bravo", each `image_path` exists and opens with Pillow.
  - `test_chunks_belong_to_their_page`: long text on page 2 only → every chunk's page is page 2; no chunk empty.
  - `test_chunk_text_overlap`: `chunk_text("x"*2000)` → each chunk ≤ 800 chars, consecutive chunks share 100 chars.
  - `test_too_many_pages_rejected_without_side_effects`: 61-page PDF → raises `TooManyPages(pages=61)`; `list_pages(case)` is `[]` and no files written under the file dir.
  - `test_scanned_pdf_has_pages_but_no_chunks`: `blank_pdf` → 1 page, `list_chunks(case) == []`.
- [ ] **Step 2:** Run `docker compose run --rm rag-api pytest tests/test_ingest.py -v` → FAIL.
- [ ] **Step 3:** Implement `ingest.py`.
- [ ] **Step 4:** Same command → PASS. Then manual: `docker compose run --rm rag-api python -c "…ingest_url(… 'https://example.com')"` produces ≥1 page image and non-empty text.
- [ ] **Step 5:** Commit `feat: ingest PDF and URL into pages and chunks`.

### Task 4: Per-case index

**Files:**
- Create: `rag_api/index.py`, `tests/test_index.py`

**Interfaces:**
- Consumes: `Store`, `Gateway.embed_text`, `Gateway.embed_multimodal`, `image_data_url`.
- Produces:
  - `async def build_case_index(store, gw, case_id) -> Usage` — embeds all chunks (text index) and all page images (image index, each page as `[{"type":"image_url",…}]`), writes `CASES_DIR/<case>/text.faiss` + `text_ids.npy` (chunk ids) and `image.faiss` + `image_ids.npy` (page ids). Empty side → no file for it. Tags `method:none, stage:index_text|index_image`.
  - `def search_text(case_id, qvec: np.ndarray, n_pages: int) -> list[tuple[int, float]]` — searches top 50 chunks, maps to page ids, dedupes keeping first (best) score, returns up to `n_pages` `(page_id, score)`.
  - `def search_image(case_id, qvec, n_pages) -> list[tuple[int, float]]`.
  - Both return `[]` when that case has no index file. They only ever open files under `CASES_DIR/<case_id>/` — this is the isolation guarantee.

- [ ] **Step 1: Write failing tests** with a fake gateway whose embeddings are deterministic one-hot vectors keyed by text/page:
  - `test_case_isolation`: cases A and B each ingested (fake pages); a query vector equal to A's page vector searched in B returns no A page ids (acceptance 2).
  - `test_text_search_dedupes_pages`: 3 chunks on page 1, 1 on page 2 → `search_text(..., 5)` returns `[page1, page2]` in score order, no duplicates.
  - `test_rebuild_after_file_delete`: delete one file's rows, rebuild → its page ids never returned (acceptance 1).
  - `test_missing_index_returns_empty`.
- [ ] **Step 2:** `docker compose run --rm rag-api pytest tests/test_index.py -v` → FAIL.
- [ ] **Step 3:** Implement `index.py` with `faiss.IndexFlatIP`.
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5:** Commit `feat: per-case FAISS text and page-image indices`.

### Task 5: Three pipelines

**Files:**
- Create: `rag_api/pipelines.py`, `tests/test_pipelines.py`

**Interfaces:**
- Consumes: `Store`, `Gateway`, `index.search_text/search_image`, `image_data_url`.
- Produces:
  - `@dataclass Query(text: str | None, image_path: Path | None)`; at least one set.
  - `async def run_turn(store, gw, case_id: int, turn_id: int, query: Query) -> None` — runs `text`, `image`, `mix` concurrently (`asyncio.gather(..., return_exceptions=True)`), each appending events via `store.append_event` and finishing with `store.save_result`. A failure in one method emits `{"type":"error","method":m,"step":s,"message":…}` + `done` for that method only.
  - `def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]` — score `Σ 1/(k + rank)`, rank starting at 1; ties broken by first appearance.
  - Event shapes exactly as spec §3.3; `retrieval.pages` items are `{"page_id","file_id","page_no","score","thumb"}` with `thumb = f"/cases/{case}/pages/{page_id}.jpg"`, `RETRIEVE_N` items ranked.
- Step order per method (spec §3.2): `caption` (only text/mix and only if `query.image_path`) → `embed_query` → `retrieve` → `generate`.
  - caption: `gen` with the image and prompt `Describe this image in one or two sentences for search. Output only the description.`; text query becomes `f"{query.text or ''}\n{caption}".strip()`.
  - image embed_query content: image part (if any) then text part (if any).
  - mix: text ranking (top 20 pages) and image ranking (top 20 pages) → `rrf` → first `RETRIEVE_N`.
- Generation prompt (system, identical for all methods):
  `Answer the user's question using only the provided document pages. Cite pages as (p.N). If the pages do not contain the answer, say "Not found in the document." Answer in the language of the question.`
  Context: text → the retrieved chunks of the first `CONTEXT_K` pages, each prefixed `[p.N]`; image → those pages as images, each preceded by text `[p.N]`; mix → images plus each page's text (first 3000 chars) prefixed `[p.N]`.

- [ ] **Step 1: Write failing tests** (fake gateway with canned stream `["第2頁", "。"]`, fake index results):
  - `test_rrf_values`: `rrf([[1,2,3],[3,1]])` → `[1, 3, 2]` (1: 1/61+1/62, 3: 1/63+1/61, 2: 1/62).
  - `test_each_method_emits_ordered_steps`: text query → for each method the step names in order are `["embed_query","retrieve","generate"]`, then a `done` with token totals; three `save_result` rows.
  - `test_caption_only_when_image_present`: image query → `caption` step for text and mix, not for image.
  - `test_same_generation_settings_for_all_methods`: recorded `gen` generate calls have identical system prompt and alias, and each carries exactly `CONTEXT_K` pages.
  - `test_one_method_failure_isolated`: fake `embed_multimodal` raises → image and mix emit `error` + `done`; text completes with an answer.
  - `test_scanned_pdf_text_method_reports_no_text` (Review Focus 1): case with pages but no chunks → text emits `error` with message `no text found in this document`; image completes.
- [ ] **Step 2:** `docker compose run --rm rag-api pytest tests/test_pipelines.py -v` → FAIL.
- [ ] **Step 3:** Implement `pipelines.py`; time each step with `time.perf_counter`, put `ms` and step `tokens` in `step_end`.
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5:** Commit `feat: text, image and mix pipelines with streamed events`.

### Task 6: HTTP API and SSE

**Files:**
- Create: `rag_api/app.py`, `tests/test_app.py`

**Interfaces:**
- Consumes: everything above; `app.state.store`, `app.state.gateway` (overridable in tests).
- Produces (JSON unless noted):
  - `POST /cases {title}` → `{id}`; `GET /cases` → list newest first; `GET /cases/{id}` → `{case, files, turns: [{turn, events}]}`; `DELETE /cases/{id}`.
  - `POST /cases/{id}/files` multipart `file` (pdf/html) or form `url` → `{file_id, pages, ingest_ms}`; ingest + index rebuild run in a worker thread; 413 on `TooManyPages`. `DELETE /cases/{id}/files/{file_id}` → rebuilds index.
  - `POST /cases/{id}/turns` multipart `text?`, `image?` → `{turn_id}`; starts `run_turn` as a background task not tied to any client.
  - `GET /turns/{turn_id}/events?after=0` → `text/event-stream`; sends stored events after `after`, then tails new ones (poll store every 100 ms) until three `done` events are sent.
  - `GET /cases/{id}/pages/{page_id}.jpg` → page image (404 if the page is not in that case).
  - `GET /` and `/static/*` → `web/`.

- [ ] **Step 1: Write failing tests** with `httpx.AsyncClient(app=…)` and the fake gateway:
  - `test_upload_ask_stream_roundtrip`: create case → upload fixture PDF → ask → read SSE until 3 `done` → `GET /cases/{id}` has 1 turn with the same events.
  - `test_ask_without_pages_is_409` (Review Focus 2): new case, ask → 409 `case has no indexed pages yet`.
  - `test_turn_completes_after_client_disconnects` (Review Focus 3): ask, read one SSE event, close the stream, wait → stored events for the turn contain 3 `done`.
  - `test_bad_query_image` (Review Focus 4): `image` = b"not an image" → 400 `invalid image`; a 6000×6000 PNG → 400 `image too large`.
  - `test_page_image_scoped_to_case`: page id of case A requested under case B → 404.
  - `test_upload_too_many_pages_is_413` (Review Focus 5): 61-page PDF → 413 with `PDF has 61 pages; the limit is 60`; `GET /cases/{id}` shows no files.
- [ ] **Step 2:** `docker compose run --rm rag-api pytest tests/test_app.py -v` → FAIL.
- [ ] **Step 3:** Implement `app.py`. On delete-case also `shutil.rmtree(CASES_DIR/<id>)`.
- [ ] **Step 4:** Same command → PASS; full suite `pytest -q` → PASS.
- [ ] **Step 5:** Commit `feat: HTTP API with SSE event streaming`.

### Task 7: Web UI and static export

**Files:**
- Create: `web/index.html`, `web/app.js`, `web/style.css`, `rag_api/export.py`, `tests/test_export.py`
- Modify: `rag_api/app.py` (add `GET /cases/{id}/export` → `text/html` attachment `case-<id>.html`)

**Interfaces:**
- `app.js` exposes `render(caseData, {replay: "live" | "timed" | "instant"})` where `caseData` is the `GET /cases/{id}` shape. Layout and behaviour exactly spec §5.1–5.2: left case list (newest first, `eval-` cases labelled), file bar with upload / URL / delete / export, per turn three columns text | image | mix each showing steps (name, ms, ⟳ while running), thumbnails (click to enlarge), streamed answer, totals `in↑ out↓ tok, total s`; input bar with text box and image attach.
- Live mode: `POST` turn then `EventSource('/turns/{id}/events')`. Offline mode: if `<script id="case-data" type="application/json">` exists, read it and replay with recorded `t_ms` gaps ("instant" toggle shows all).
- `export.py`: `def export_case(store, case_id) -> str` — reads `web/index.html`, inlines `app.js` and `style.css`, embeds case data JSON with every `thumb` and query image rewritten to a `data:image/jpeg;base64,…` (max width 400).

- [ ] **Step 1: Write failing tests** in `tests/test_export.py`:
  - `test_export_is_self_contained`: export a case with one finished turn → output contains `id="case-data"`, contains `data:image/jpeg;base64,`, and contains no `src="/`, `href="/` or `/cases/` strings.
  - `test_export_embeds_all_events`: parsed `case-data` JSON has the same event count as the store.
- [ ] **Step 2:** `docker compose run --rm rag-api pytest tests/test_export.py -v` → FAIL.
- [ ] **Step 3:** Implement `export.py`, the endpoint, and the three web files.
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5:** Manual check with the `run` skill: `docker compose up -d`, open `http://localhost:8000`, create 3 cases, upload `/tmp/pixelrag-spike/pixelrag-paper.pdf` (copy into `data/`), ask a text, an image and a text+image question; confirm acceptance 3–6 and that a downloaded export opens offline from `file://` and replays. Screenshot into the commit description.
- [ ] **Step 6:** Commit `feat: plain HTML UI with live streaming and static export`.

### Task 8: Goldset builder

**Files:**
- Create: `eval/goldset.py`, `tests/test_goldset.py`

**Interfaces:**
- Produces:
  - CLI `python -m eval.goldset` → downloads `data/samples.json` from `https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/main/data/samples.json` and the chosen PDFs from `https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/resolve/main/documents/<doc_id>` into `data/eval/docs/`; writes `data/eval/goldset.jsonl` (format spec §7.4) and `data/eval/queries/*.png`.
  - `def select(samples: list[dict], page_counts: dict[str, int], max_pages: int = 20) -> list[dict]` — spec §7.2 rules: answerable, single evidence page (`ast.literal_eval`), docs ≤ `max_pages`; pick 3 docs maximising Figure/Chart/Table questions; 4 text questions = 2 visual-evidence + 2 `Pure-text (Plain-text)`; returns rows tagged `input_type:"text"`. If fewer than 3 docs qualify, retry with `max_pages=40`.
  - `def extract_query_image(pdf: Path, page_no: int, out: Path) -> bool` — `pdfimages -png -f N -l N`, keep the largest image with both sides ≥ 200 px; False if none.
  - Image rows: 3 `image` rows (no question/answer) and 3 `text+image` rows (Figure/Chart questions + extracted image), each from a different evidence page where `extract_query_image` succeeded.

- [ ] **Step 1: Write failing tests:**
  - `test_select_rules`: synthetic samples including unanswerable, multi-page, over-long doc → none of those selected; exactly 4 text rows, 2 with visual sources.
  - `test_extract_query_image_picks_largest`: fixture PDF with a 300×300 and a 100×100 image on page 1 → output is 300×300; page without images → False.
- [ ] **Step 2:** `docker compose run --rm rag-api pytest tests/test_goldset.py -v` → FAIL.
- [ ] **Step 3:** Implement `goldset.py`; downloads via `urllib`, files only under `data/eval/`.
- [ ] **Step 4:** Same command → PASS. Then run the CLI in the container; confirm `goldset.jsonl` has 10 rows (4/3/3) and open the 6 query images to spot-check them (spec §7.3 "人工抽查").
- [ ] **Step 5:** Commit `feat: MMLongBench goldset builder with generated image queries`.

### Task 9: Eval runner, scoring and report

**Files:**
- Create: `eval/mmlb_score.py`, `eval/run_eval.py`, `eval/report.py`, `tests/test_scoring.py`, `tests/test_report.py`

**Interfaces:**
- `mmlb_score.py`: `def eval_score(gt, pred, answer_format: str) -> float` — port of MMLongBench-Doc `eval/eval_score.py` (Int equality; Float `isclose(rel_tol=0.01)` with % handling; Str/None exact for URL/file/date/number-like else ANLS ≥ 0.5; List same length, sorted, min item score). Header comment: source URL and Apache-2.0 attribution. `async def extract_answer(gw, question, long_answer) -> str` uses alias `judge` with MMLongBench's answer-extraction prompt (copy `eval/prompt_for_answer_extraction.md` verbatim into a constant with attribution).
- `run_eval.py`: CLI `python -m eval.run_eval --base http://localhost:8000 --rounds 3` — one case per doc titled `eval-<doc stem>` with `source="eval"`, uploads the PDF, asks every goldset row of that doc as a turn, waits for 3 `done`; writes one JSON line per (round, row, method) to `data/eval/results.jsonl`: `{round,id,input_type,method,ranked_page_nos,answer,tokens_in,tokens_out,step_ms:{…},total_ms,case_id,turn_id}`. Rounds 2–3 reuse the round-1 cases (new turns) — ingest timed once.
  Needs `source` on `POST /cases` — add optional `source` field to Task 6's endpoint (default `"ui"`).
- `report.py`: `def hit_at_k(ranked: list[int], gold: list[int], k: int) -> int`; `def mrr(ranked, gold) -> float`; CLI writes `report.html` (single file, no external assets) with spec §6.4 sections 1–4; latency/tokens = median over rounds; accuracy from round 1; answer score only for non-`image` rows; links `http://localhost:8000/#case=<id>`.

- [ ] **Step 1: Write failing tests:**
  - `test_hit_and_mrr`: ranked `[4,2,9]`, gold `[2]` → hit@1 0, hit@3 1, mrr 0.5; gold `[7]` → mrr 0.
  - `test_eval_score_rules`: `("18.29%", "18.3%", "Float") → 1.0`; `("5", "6", "Int") → 0.0`; `("Apple Inc", "Apple Inc", "Str") → 1.0`; `("Apple Inc", "Banana", "Str") → 0.0`; `(["a","b"], ["b","a"], "List") → 1.0`; `(["a","b"], ["a"], "List") → 0.0`.
  - `test_report_tables`: 2 fake result lines per method → HTML contains a row per method × input_type with the computed Hit@1 and the words `案例研究` (limitations section).
- [ ] **Step 2:** `docker compose run --rm rag-api pytest tests/test_scoring.py tests/test_report.py -v` → FAIL.
- [ ] **Step 3:** Implement the three modules (+ `source` field in `app.py`).
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5:** Live: `docker compose run --rm rag-api python -m eval.run_eval --base http://rag-api:8000 --rounds 3 && python -m eval.report` → `report.html` exists; eval cases visible in the UI (acceptance 7–9).
- [ ] **Step 6:** Commit `feat: evaluation runner, MMLongBench scoring and report`.

### Task 10: MCP server and Hermes bonus

**Files:**
- Create: `rag_api/mcp_server.py`, `tests/test_mcp.py`
- Modify: `docker-compose.yml` (expose MCP over streamable HTTP on port 8001 via a second command or mount in `app.py`)

**Interfaces:**
- Tools (FastMCP, same `Store`/`Gateway`): `create_case(title) -> {case_id}`, `ingest(case_id, source: str)` (path inside `data/uploads/` or http(s) URL), `ask(case_id, question: str, image_path: str | None = None, method: str = "all") -> {results: {method: {answer, pages, total_ms, tokens}}}` — runs `run_turn` and waits for completion, returns stored results (filtered by `method`).

- [ ] **Step 1: Write failing test** `test_mcp_ask_returns_three_methods`: call the tool functions directly with the fake gateway and fixture PDF → `ask(...)["results"]` has keys `text,image,mix`, each with a non-empty `answer`.
- [ ] **Step 2:** `pytest tests/test_mcp.py -v` (in container) → FAIL.
- [ ] **Step 3:** Implement `mcp_server.py`.
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5:** Manual bonus (acceptance 13): `hermes mcp add` pointing to `http://localhost:8001/mcp`, in Hermes Desktop ask it to create a case, ingest the PixelRAG paper and ask "find the architecture diagram"; screenshot.
- [ ] **Step 6:** Commit `feat: MCP server over the same RAG core`.

### Task 11: README finish and demo script

**Files:**
- Modify: `README.md`

- [ ] **Step 1:** Add `## 快速開始`: copy `env.sample` → `.env`, `docker compose up -d`, open `http://localhost:8000`, LiteLLM UI `http://localhost:4000/ui`, run tests, build goldset, run eval, MCP URL. Every command copied from a run that worked in Tasks 1–10.
- [ ] **Step 2:** Add `## Demo 錄影腳本` (acceptance 11): three cases, ~1 min each — (1) text question on a PDF, (2) image-only query (以圖搜圖), (3) text+image — plus showing LiteLLM UI filtered by `method:image` and exporting one case.
- [ ] **Step 3:** Update §8 "提案" rows to what was actually built; record any Task 2 fallback.
- [ ] **Step 4:** `grep -ri` the repo for the provider name → no matches. Commit `docs: quick start and demo script`.
