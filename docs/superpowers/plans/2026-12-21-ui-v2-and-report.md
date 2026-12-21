# UI v2 and Academic Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the v0.1 UI with an Open WebUI-like three-pane app (project page, academic report, chat sessions with a per-session file panel, ground truth in evaluation cases), rewrite the evaluation report in academic format with verified citations and SVG figures, and build a read-only single-file showcase for GitHub Pages.

**Architecture:** Backend gains background ingest with per-file status/progress, auto session titles, and endpoints serving README and the generated reports; the static export is removed. The report generator becomes an academic document builder (en + zh-TW) with inline SVG charts. The frontend is rewritten as one dark single-page app with collapsible sidebars, using vendored marked, DOMPurify and mermaid.

**Tech Stack:** unchanged backend (Python 3.12, FastAPI, SQLite, pytest in docker); frontend plain HTML/JS/CSS with vendored `marked`, `dompurify`, `mermaid` (no build step).

**Spec:** [docs/superpowers/specs/2026-12-21-ui-v2-and-report-design.md](../specs/2026-12-21-ui-v2-and-report-design.md) (wins over README where they differ); base spec [README.md](../../../README.md).

## Global Constraints

- Never write the LLM API provider's name anywhere. The H100 endpoint is described only as "H100 with vLLM".
- Agents never read or print `.env`; live calls run inside containers.
- Project artifacts are English; `README.zh-TW.md` and `report.zh-TW.html` are the Traditional Chinese companions and must be kept in sync.
- The report has no model developer/origin columns.
- Every reference in the report is checked online (title, authors, venue, year, URL) before it is written; no reference from memory.
- Tests: `docker compose run --rm --no-deps rag-api pytest -q` stays green after every task.
- Platform runs on host port `RAG_API_PORT` (currently 8080; 8000 is used by another local program).
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Two uploads in quick succession in one session** → both appear immediately with their own progress and both end `ready`; questions get 409 `case has no indexed pages yet` until both are indexed. Test in Task 1.
2. **Server restart while a file is ingesting** → on startup that file becomes `failed` with error `interrupted`, not `ingesting` forever. Test in Task 1.
3. **Render failure after the synchronous checks pass** (e.g. pdf2image error) → the file stays listed as `failed` with its error and contributes no pages; deleting it removes it. Test in Task 1.
4. **Answer text containing HTML/script** → rendered markdown is passed through `DOMPurify.sanitize` before insertion; no raw `innerHTML` of model output anywhere. Test (static check) in Task 3.
5. **Report page before any evaluation exists** → `GET /report` is 404 and the UI shows "No report yet — run the evaluation (see Quick start)". Test in Task 1 (API) and Task 3 (copy present).
6. **Showcase opened from GitHub Pages or a local file** → no request to `/cases`, `/readme`, `/report` or any other server path; everything comes from the embedded data. Test in Task 5.

---

## File Structure

```
rag_api/store.py      # + files.size_bytes/status/progress/error, cases title update, mark_interrupted_ingests()
rag_api/ingest.py     # + check_pdf() sync validation; progress callback
rag_api/index.py      # + optional progress callback in build_case_index
rag_api/app.py        # upload -> 202 + background ingest; /readme, /report, /report.zh-TW; titles; export removed
rag_api/export.py     # keeps case_detail only (export_case removed)
eval/report.py        # academic report builder (en, zh-TW) + svg charts
eval/figures.py       # inline SVG chart helpers (bar charts)
eval/references.py    # verified reference list + BibTeX
eval/annotations.py   # turn_id -> round, gold, per-method rank/score (from results.jsonl + goldset.jsonl)
eval/showcase.py      # builds docs/index.html (single self-contained file)
docs/index.html       # committed build output for GitHub Pages
web/index.html, web/app.js, web/style.css   # rewritten SPA
web/vendor/{marked.min.js, purify.min.js, mermaid.min.js}
tests/test_app.py, tests/test_store.py, tests/test_report.py, tests/test_web.py (renamed from export UI checks)
README.md, README.zh-TW.md
```

---

### Task 1: Background ingest, file status, titles, readme/report endpoints

**Files:**
- Modify: `rag_api/store.py`, `rag_api/ingest.py`, `rag_api/index.py`, `rag_api/app.py`, `rag_api/export.py`
- Modify tests: `tests/test_store.py`, `tests/test_app.py`, `tests/test_export.py` (drop export tests; keep `case_detail` coverage via app tests)

**Interfaces:**
- Store:
  - `files` gets columns `size_bytes INTEGER`, `status TEXT NOT NULL DEFAULT 'ingesting'` (`ingesting|ready|failed`), `progress TEXT`, `error TEXT`; schema migration via `ALTER TABLE … ADD COLUMN` guarded by `PRAGMA table_info` so the existing `data/rag.db` keeps its cases.
  - `set_file_progress(file_id, progress: str)`, `set_file_ready(file_id, pages, ingest_ms)` (replaces `set_file_ingested`, sets status `ready`, progress NULL), `set_file_failed(file_id, error: str)`, `set_case_title(case_id, title)`, `mark_interrupted_ingests() -> int` (all `ingesting` → `failed`/`interrupted`).
- Ingest: `check_pdf(pdf: Path) -> int` (pages; raises `UnreadablePdf`/`TooManyPages`, no store side effects); `ingest_pdf(..., on_progress: Callable[[str], None] | None = None)` reports `"rendering"` then `"text i/N"`; `ingest_pdf` no longer deletes the file row on failure (caller marks it failed). Same `on_progress` for `ingest_url` (`"rendering"`).
- Index: `build_case_index(store, gw, case_id, on_progress=None)` reports `"indexing i/N"` (pages + chunks embedded so far / total).
- API:
  - `POST /cases {title?: str = "New chat", source}`.
  - `POST /cases/{id}/files` → **202** `{file_id}` after synchronous checks: extension (400), URL scheme (400), `check_pdf` (400 `could not read PDF` / 413 `PDF has N pages; the limit is 60`); writes `size_bytes`; starts a background task: ingest → index → `set_file_ready`; on exception `set_file_failed(file_id, message)` and removes its page images (keeps the row). Increments/decrements the per-case `ingesting` counter around the task.
  - `GET /cases/{id}/files` → list with `id,name,kind,size_bytes,pages,ingest_ms,status,progress,error` (the UI polls this every 1 s while any file is `ingesting`).
  - First question in a session titled "New chat" → title = question text (≤ 60 chars) or, if the first file is uploaded before any question, the file name.
  - `GET /readme` → `README.md` as `text/markdown`; `GET /report` and `GET /report.zh-TW` → `data/eval/report.html` / `report.zh-TW.html` as HTML, 404 `no report yet` if missing.
  - `GET /cases/{id}/export` and `export_case` removed.
  - App startup calls `store.mark_interrupted_ingests()`.
  - Evaluation annotations (`eval/annotations.py`): `load_annotations(eval_dir: Path) -> dict[int, dict]` keyed by `turn_id`, value `{"round": int, "gold_pages": [int], "reference": str | None, "methods": {m: {"rank": int | None, "score": float | None, "pred": str | None}}}`; `rank` = 1-based position of the first gold page in `ranked_page_nos` or None. Missing files → `{}`.
  - `case_detail` (used by `GET /cases/{id}`) attaches `turn["eval"] = annotation` for turns found in the annotations and **drops turns whose annotation round > 1**. Live turns have no `eval` key.

- [ ] **Step 1: Write failing tests** (adapt `tests/test_app.py` helpers to wait for `status == "ready"` by polling `GET /cases/{id}/files`):
  - `test_upload_returns_202_then_ready`: upload 2-page PDF → 202; poll → `status == "ready"`, `pages == 2`, `size_bytes == len(pdf bytes)`, `progress is None`.
  - `test_progress_is_reported`: monkeypatch `ingest_pdf` to call `on_progress("text 1/2")` and block on an `threading.Event`; poll sees `progress == "text 1/2"`; release → ready.
  - `test_two_uploads_both_ready_and_409_meanwhile` (Review Focus 1).
  - `test_render_failure_marks_file_failed` (Review Focus 3): monkeypatch `ingest_pdf` to raise `RuntimeError("boom")` → file `status == "failed"`, `error` contains `boom`, case has no pages; `DELETE` removes it.
  - `test_interrupted_ingest_marked_failed_on_startup` (Review Focus 2): store with a file `ingesting` → `create_app(store=…)` → file `failed`, error `interrupted`.
  - `test_corrupt_pdf_is_400_without_file_row` and `test_upload_too_many_pages_is_413` keep their current assertions (synchronous).
  - `test_session_title_from_first_question` and `test_session_title_from_first_file`.
  - `test_readme_and_report_endpoints` (Review Focus 5): `/readme` returns text starting `# multi-rag-lab`; `/report` 404 `no report yet` when `data/eval/report.html` is missing (monkeypatch the path to tmp), 200 HTML when present.
  - `test_eval_annotations_attached_round_one_only`: write a tiny `results.jsonl` (turn 1 round 1, turn 2 round 2, ranks `[4, 2]` with gold `[2]`, score 0.5) and `goldset.jsonl` into a tmp eval dir → `GET /cases/{id}` shows turn 1 with `eval.methods.text.rank == 2`, `eval.reference`, and no turn 2; a live turn in another case has no `eval`.
  - `test_store_migrates_old_files_table`: create a DB with the v0.1 `files` schema and a row, open `Store` → row still listed with `status == "ready"`.
  - Delete `tests/test_export.py` export tests; keep `test_ui_copy_is_english` (moved to `tests/test_web.py` in Task 3).
- [ ] **Step 2:** Run `docker compose run --rm --no-deps rag-api pytest -q tests/test_app.py tests/test_store.py` → new tests FAIL.
- [ ] **Step 3:** Implement the interfaces above. Existing v0.1 rows: migration sets `status='ready'` for rows that have `pages` not NULL, else `failed`.
- [ ] **Step 4:** Same command → PASS; then the full suite → PASS.
- [ ] **Step 5:** Commit `feat: background ingest with file status/progress, session titles, readme/report endpoints`.

### Task 2: Academic report with SVG figures and verified references

**Files:**
- Create: `eval/figures.py`, `eval/references.py`
- Modify: `eval/report.py`, `tests/test_report.py`

**Interfaces:**
- `figures.bar_chart(groups: list[str], series: dict[str, list[float | None]], *, y_label: str, y_max: float | None = None, fmt: str = "{:.2f}") -> str` — returns a standalone `<svg>` (grouped bars, value labels, legend, `role="img"` + `<title>`). Colours: text `#2f6fb3`, image `#b3562f`, mix `#3d8b4f` (same as the UI); `None` draws no bar and a "n/a" label. Read the `dataviz` skill before writing it.
- `references.REFERENCES: list[dict]` with keys `key, text, url` (rendered as "[n] text" with an anchor `ref-<key>`), and `BIBTEX: str` for "How to cite".
- `report.build_report(results, gold, ingest_ms, lang="en", run_date: str = "") -> str` producing the section order in the design doc. Figures: Fig. 1 architecture (inline SVG, simple boxes and arrows drawn by a helper in `figures.py`), Fig. 2 Hit@1 by method × input type, Fig. 3 MRR, Fig. 4 answer score (text and text+image only), Fig. 5 median latency per step stacked or grouped, Fig. 6 median input/output tokens. Tables: Table 1 research questions, Table 2 dataset (doc, pages, questions by type), Table 3 models and access, Table 4 experimental settings, Table 5 accuracy, Table 6 efficiency, Table A1 per-question outcomes. Discussion includes the measured RRF finding: in the slide deck, 10 of 15 pages have no text layer, the gold pages of all three text+image questions are among them, and RRF ranks pages found by both lists above pages found by one (numbers computed from the data, not hard-coded, via a helper that counts text-less pages per document from `data/rag.db` passed in as `textless: dict[str, tuple[int, int]]`).
- `main()` writes `report.html` and `report.zh-TW.html`, with `run_date` = date of the results file.

- [ ] **Step 1: Verify references online** (web fetch each; record title, authors, venue, year, URL exactly as published): MMLongBench-Doc (NeurIPS 2024 D&B, arXiv 2407.01523), PixelRAG (arXiv 2606.28344), Reciprocal Rank Fusion (Cormack, Clarke, Büttcher, SIGIR 2009), BGE M3-Embedding (arXiv 2402.03216 / ACL Findings 2024), FAISS (Douze et al., "The Faiss library"), vLLM / PagedAttention (Kwon et al., SOSP 2023), ANLS (Biten et al., ICCV 2019, Scene Text VQA), LiteLLM (BerriAI, software, version from the running container). Any entry that cannot be verified is left out, and the ledger says so.
- [ ] **Step 2: Write failing tests** in `tests/test_report.py`:
  - `test_section_order`: headings appear in order: Abstract, 1 Introduction, 2 Methods, 3 Results, 4 Discussion, 5 Limitations, 6 Conclusion, How to cite, References, Appendix A.
  - `test_personal_experiment_disclosure`: contains `Personal experiment report, not peer-reviewed` and `Personal experiment`.
  - `test_citations_resolve`: every `href="#ref-…"` has a matching `id="ref-…"` and every reference is cited at least once.
  - `test_figures_are_inline_svg`: ≥ 5 `<svg` elements, no `<img src="http`, no `<script`.
  - `test_models_table`: contains `H100 with vLLM` three times in the models table and `OpenRouter API` once; contains none of the words `Alibaba`, `BAAI`, `MongoDB`.
  - `test_rrf_finding_uses_data`: with `textless={"d.pdf": (10, 15)}` the Discussion contains `10 of 15`.
  - Keep the existing accuracy-row regexes (adapted to the new table markup) and the zh-TW checks (`lang="zh-Hant"`, `個人實驗`).
  - `test_bar_chart_svg`: `bar_chart(["a","b"], {"text":[0.5,None]}, y_label="Hit@1")` returns `<svg` with one `<rect` per non-None value plus legend swatches, and the text `n/a`.
- [ ] **Step 3:** Run `docker compose run --rm --no-deps rag-api pytest -q tests/test_report.py` → FAIL.
- [ ] **Step 4:** Implement `figures.py`, `references.py`, `report.py`.
- [ ] **Step 5:** Same command → PASS; full suite → PASS. Regenerate both reports from the existing `data/eval/results.jsonl`; open `report.html` screenshot via pixelshot and look at it (figures legible, tables readable).
- [ ] **Step 6:** Commit `feat: academic-format report with SVG figures and verified references`.

### Task 3: Frontend v2

**Files:**
- Rewrite: `web/index.html`, `web/app.js`, `web/style.css`
- Create: `web/vendor/marked.min.js`, `web/vendor/purify.min.js`, `web/vendor/mermaid.min.js` (download pinned versions from the npm registry tarballs; record versions in a comment at the top of `index.html`)
- Create: `tests/test_web.py` (move `test_ui_copy_is_english` here)

**Behaviour** (design doc "Layout"): dark theme; left sidebar (collapse button, items `multi-rag-lab`, `Report`, `+ New chat`, `History` list with `eval` tags, active highlight); centre views selected by hash `#project`, `#report`, `#case=<id>`; right sidebar (collapse button) only in case view, listing files with name, size (KB/MB), pages, ingest time, status (spinner + progress text while `ingesting`, red error when `failed`), delete `×`, upload button + drag-and-drop zone (PDF/HTML), `+ URL`; polls `GET /cases/{id}/files` every 1 s while any file is ingesting. Chat view: per turn a header with local timestamp `YYYY-MM-DD HH:mm` from `turn.created_at`, question text and query image thumbnail; three columns as today; answer rendered with `DOMPurify.sanitize(marked.parse(text))` (re-rendered on each token batch, throttled to 100 ms); composer with text box, image attach (image types only) and Send. Project view: `GET /readme` → markdown → sanitize → insert; ```mermaid blocks rendered with `mermaid.run`. Report view: `<iframe src="/report">` filling the centre, with a link "繁體中文" to `/report.zh-TW`; on 404 show "No report yet — run the evaluation (see Quick start)."

Evaluation turns (`turn.eval` present): a **Ground truth** box under the question (gold pages; reference answer when not null); per column a line "gold at rank N ✓" (green) or "gold not in top 5 ✗" (red), the gold thumbnail with a green border, and "answer score 0.62 · extracted: …" when `score` is not null.

Static mode: all data access goes through one `source` object with `listCases()`, `getCase(id)`, `getFiles(id)`, `readme()`, `report(lang)`. Live mode implements it with `fetch`; static mode reads `window.SHOWCASE` (embedded JSON). In static mode the composer, uploads, + URL, file delete and New chat are disabled (rendered with `disabled` and a tooltip), a top banner reads "Read-only showcase — live chat runs locally (see Quick start)", case view replays with recorded timing plus a "Show all" button, and the report iframe uses `srcdoc`.

- [ ] **Step 1: Write failing tests** in `tests/test_web.py`:
  - `test_ui_copy_is_english` (moved; also covers new copy) — no CJK in `index.html`/`app.js` except the literal link text `繁體中文`, which the test allows explicitly.
  - `test_vendor_scripts_local`: `index.html` loads `/static/vendor/marked.min.js`, `/static/vendor/purify.min.js`, `/static/vendor/mermaid.min.js`; each file exists and is > 10 KB; no `http://`/`https://` script or stylesheet URLs.
  - `test_model_output_is_sanitized` (Review Focus 4): in `app.js`, every assignment to `.innerHTML` has `DOMPurify.sanitize(` on its right-hand side (regex over lines).
  - `test_no_report_copy_present` (Review Focus 5): `app.js` contains `No report yet`.
  - `test_data_access_goes_through_source`: in `app.js`, `fetch(` appears only inside the live `source` implementation block (between markers `// live source start` / `// live source end`).
  - `test_ground_truth_copy_present`: `app.js` contains `Ground truth`, `gold at rank`, `gold not in top 5`.
- [ ] **Step 2:** `docker compose run --rm --no-deps rag-api pytest -q tests/test_web.py` → FAIL.
- [ ] **Step 3:** Vendor the three libraries; implement the three web files.
- [ ] **Step 4:** Same command → PASS; full suite → PASS; `node --check web/app.js`.
- [ ] **Step 5: Manual check with screenshots** (pixelshot inside the running rag-api container against `http://localhost:8000`, viewport 1400): project view (README + rendered diagram), report view, an eval case (timestamps, markdown, right panel with sizes/pages/times), collapsed left and right sidebars, a live upload showing progress. Fix what looks wrong.
- [ ] **Step 6:** Commit `feat: Open WebUI-style frontend with project, report and session views`.

### Task 4: Read-only single-file showcase

**Files:**
- Create: `eval/showcase.py`, `tests/test_showcase.py`, `docs/index.html` (build output, committed)

**Interfaces:**
- `build_showcase(store: Store, eval_dir: Path, readme: str) -> str` — reads `web/index.html`, inlines `style.css`, `app.js` and the three vendor scripts, and embeds `<script id="showcase-data" type="application/json">` (every `<` escaped as `\u003c`) with `{readme, report: {en, "zh-TW"}, cases: [case_detail(...) for eval cases only], files: {case_id: [...]}}`. Every `thumb` and `query_image_url` becomes a `data:image/jpeg;base64,…` (max width 400, JPEG quality 70). A small inline script sets `window.SHOWCASE` from that block before `app.js` runs.
- CLI `python -m eval.showcase` writes `docs/index.html` and prints its size.

- [ ] **Step 1: Write failing tests** in `tests/test_showcase.py` (fixture: store with one eval case + one live case, a tiny results/goldset, two page images):
  - `test_single_file_no_server_paths` (Review Focus 6): output has no `src="/`, `href="/`, `src="http`, `<link rel="stylesheet" href=`; the embedded JSON has no `/cases/`, `/turns/`, `/readme`, `/report`.
  - `test_only_eval_cases_included`: embedded cases are exactly the eval case; the live case's title does not appear.
  - `test_ground_truth_embedded`: the eval turn carries `eval.gold_pages` and method ranks.
  - `test_attribution_and_banner`: contains `CC BY-NC 4.0` and `Read-only showcase`.
  - `test_size_reasonable`: output under 15 MB.
- [ ] **Step 2:** `docker compose run --rm --no-deps rag-api pytest -q tests/test_showcase.py` → FAIL.
- [ ] **Step 3:** Implement `eval/showcase.py`; add the attribution line to the static-mode banner area in `app.js`.
- [ ] **Step 4:** Same command → PASS; full suite → PASS. Build `docs/index.html` from the real data; copy it outside the container's server and screenshot it with pixelshot as a local file (plain path, not `file://`): project view, report view, an eval case with ground truth; check disabled composer and banner. Record the file size.
- [ ] **Step 5:** Commit `feat: read-only single-file showcase for GitHub Pages` (includes `docs/index.html`).

### Task 5: README (en + zh-TW) and demo script

**Files:** Modify `README.md`, `README.zh-TW.md`

- [ ] **Step 1:** Update §5 Frontend (new layout sketch and behaviour), §2.2 components (no export), §9 acceptance (drop 12; add: collapsible sidebars; per-session file panel with size/pages/time/progress; timestamps; markdown answers; in-app project and report pages), Quick start (report viewing in-app at `#report`; remove export), Demo script (no export step; show Report page instead), a **Showcase** section (`python -m eval.showcase` writes `docs/index.html`; publish with GitHub Pages → Settings → Pages → Deploy from a branch → `main`, folder `/docs`), and add **Results** with the headline numbers from `data/eval/results.jsonl` and the RRF finding, linking to the report. Mirror every change in `README.zh-TW.md`.
- [ ] **Step 2:** `git grep -i` the repo for the provider name and for `Export HTML`/`export_case` → no matches.
- [ ] **Step 3:** Full suite → PASS. Commit `docs: README and demo for UI v2 and results`.
