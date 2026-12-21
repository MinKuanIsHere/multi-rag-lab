# v3: Configurable Models, Shared Diagrams, Overview Page, Light/Dark — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the models configurable through env, draw three shared diagrams used by README/report/app, turn the project page into a data-driven overview with worked examples and documented limitations, and add light/dark themes.

**Architecture:** One settings reader (`rag_api/models.py`) feeds LiteLLM (via compose env), the report, the overview and the methods diagram. `eval/figures.py` renders the three diagrams once (SVG files for README, inline strings for report/overview). `eval/overview.py` builds the overview HTML fragment from the same data helpers as the report; the app serves it at `/overview` and the showcase embeds it. Theme = CSS variables switched by `data-theme` on `<html>`.

**Tech Stack:** unchanged; mermaid removed.

**Spec:** [docs/superpowers/specs/2026-12-22-v3-models-diagrams-overview-design.md](../specs/2026-12-22-v3-models-diagrams-overview-design.md) (wins), then the v2 design and README.

## Global Constraints

- Never write the LLM API provider's name anywhere. Defaults never contain it.
- Agents never read or print `.env`. New env vars get defaults in `docker-compose.yml` (`${VAR:-default}`) so the user's existing `.env` keeps working; the user adds `LLM_ACCESS_LABEL=H100 with vLLM` themselves.
- Default model strings: `GEN_MODEL=openai/Qwen4-35B-A3B`, `JUDGE_MODEL=openai/gpt-oss-120b`, `TEXT_EMBED_MODEL=openai/bge-m3`, `IMG_EMBED_MODEL=openrouter/mongodb/voyage-multimodal-3.5`; labels `LLM_ACCESS_LABEL=OpenAI-compatible API`, `IMG_ACCESS_LABEL=OpenRouter API`. Display name = text after the first `/` (`mongodb/voyage-multimodal-3.5` keeps its vendor path: strip only the LiteLLM provider prefix `openai/` or `openrouter/`).
- Diagram and app copy is English; README.zh-TW.md and report.zh-TW.html stay in sync with their English counterparts.
- Series colours: light `#257de0 / #f47230 / #00b894`, dark `#338ced / #e76624 / #00a888` (validated; text / image / mix).
- Tests: `docker compose run --rm --no-deps rag-api pytest -q` green after every task. Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **User's `.env` has none of the new variables** → stack still starts with the defaults and the smoke test passes. Checked live in Task 1.
2. **A model string without a provider prefix** (e.g. `GEN_MODEL=gpt-oss-120b`) → display name is the string unchanged, no crash. Test in Task 1.
3. **Overview before any evaluation** (no results/goldset files) → page renders purpose, diagrams, models and usage, and says "No evaluation results yet" instead of failing. Test in Task 3.
4. **Theme toggle with the system set to dark, user chooses light, page reloads** → stays light. Test (static) in Task 4.
5. **README rendered on GitHub** → the three diagram images resolve (relative paths `docs/figures/*.svg` exist and are committed). Test in Task 5.

---

### Task 1: Models from env

**Files:** Create `rag_api/models.py`, `tests/test_models.py`. Modify `litellm/config.yaml`, `docker-compose.yml`, `env.sample`, `rag_api/gateway.py` (direct OpenRouter path uses `IMG_EMBED_MODEL`), `eval/report.py` (models table from `models.py`).

**Interfaces:**
- `@dataclass ModelSpec(alias: str, role: str, model: str, access: str)` with `display` property (prefix stripped per Global Constraints).
- `def model_specs(env: Mapping[str, str] = os.environ) -> list[ModelSpec]` — four entries in order gen, judge, text-embed, img-embed; roles: "generation (all three methods), image captions", "judge (answer extraction)", "text embedding", "image and text+image embedding"; access = `LLM_ACCESS_LABEL` for the first three, `IMG_ACCESS_LABEL` for the last.
- `report.build_report(..., models: list[ModelSpec] | None = None)`; `None` → `model_specs()`. The models table and the methods diagram (Task 2) use it.

- [ ] **Step 1: Failing tests** `tests/test_models.py`:
  - `test_defaults` — empty env → displays `Qwen4-35B-A3B`, `gpt-oss-120b`, `bge-m3`, `mongodb/voyage-multimodal-3.5`; accesses `OpenAI-compatible API` ×3, `OpenRouter API`.
  - `test_env_overrides` — `GEN_MODEL=openai/my-model`, `LLM_ACCESS_LABEL=H100 with vLLM` → gen display `my-model`, access `H100 with vLLM`.
  - `test_unprefixed_model` (Review Focus 2) — `GEN_MODEL=gpt-oss-120b` → display `gpt-oss-120b`.
  - In `tests/test_report.py`: `test_models_table` passes `models=model_specs({"LLM_ACCESS_LABEL": "H100 with vLLM"})` and keeps its assertions; new `test_models_table_follows_env` with `GEN_MODEL=openai/other-gen` → table contains `other-gen`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement; `litellm/config.yaml` `model: os.environ/GEN_MODEL` etc.; compose passes the six vars with defaults to `litellm`, `rag-api`, `mcp`; `env.sample` documents them.
- [ ] **Step 4:** Tests PASS; full suite PASS. Live (Review Focus 1): `docker compose up -d --force-recreate litellm rag-api mcp` with the unchanged `.env`, then `docker compose run --rm rag-api python -m rag_api.smoke` → 4 PASS.
- [ ] **Step 5:** Commit `feat: models and access labels configurable through env`.

### Task 2: Three shared diagrams

**Files:** Modify `eval/figures.py`, `eval/report.py`, `tests/test_report.py`; create `tests/test_figures.py`, `docs/figures/{system,methods,ingest}.svg`; delete `web/vendor/mermaid.min.js` and its script tag/usage in `web/index.html`, `web/app.js`, `eval/showcase.py`.

**Interfaces:**
- `figures.system_svg() -> str`, `figures.methods_svg(models: list[ModelSpec]) -> str`, `figures.ingest_svg() -> str` — standalone light-background SVGs (`role="img"`, `<title>`), English labels, same font stack as charts.
  - system: Browser (web UI) ⇄ rag-api (HTTP+SSE: cases, files, turns, events) and mcp (MCP tools) → SQLite (cases, files, pages, chunks, turns, events) and per-case FAISS + page images on disk → LiteLLM proxy (+Postgres, tags/tokens/latency) → LLM endpoint (access label) and image-embedding endpoint (access label); evaluation scripts → rag-api.
  - methods: three lanes (Text / Image / Mixed RAG, series colours) × steps caption → embed query → retrieve → generate, each box naming what is embedded/retrieved and the model display name (text-embed for text lane, img-embed for image lane, both + RRF k=60 for mixed; generator for all; caption only when the query has an image).
  - ingest: PDF → PixelRAG render (200 DPI, 1 image/page) and pdftotext per page → chunks 800/100 with page number → bge-m3 text index; page images → multimodal page index; HTML/URL → pixelshot tiles + page text; side note "stored per page: file, page number, image, text".
- `python -m eval.figures` writes the three files (models from env).
- Report: Figure 1 = system, new Figure 2 = methods (in 2.1), new Figure 3 = ingest (in 2.1); result figures renumber; `fig_arch` captions updated en + zh.

- [ ] **Step 1: Failing tests** `tests/test_figures.py`: each SVG parses with `xml.etree.ElementTree`, has a `<title>`; `methods_svg` contains `Text RAG`, `Image RAG`, `Mixed RAG`, `RRF`, and the display names of all four default models; `ingest_svg` contains `pdftotext`, `200 DPI`, `page number`; `system_svg` contains `LiteLLM`, `SQLite`, `FAISS`, `MCP`. `tests/test_report.py::test_report_has_three_diagrams` — the report contains the three SVG `<title>`s in order. `tests/test_web.py::test_no_mermaid` — no `mermaid` in `web/index.html`, `web/app.js`; `web/vendor/mermaid.min.js` absent.
- [ ] **Step 2:** FAIL. **Step 3:** Implement; regenerate `docs/figures/*.svg`. **Step 4:** PASS; screenshot the three SVGs (pixelshot on the files) and fix overlaps. **Step 5:** Commit `feat: system, methods and ingest diagrams shared by README, report and app`.

### Task 3: Overview page with worked examples and documented limitations

**Files:** Create `eval/overview.py`, `eval/findings.py`, `tests/test_overview.py`. Modify `eval/report.py` (Discussion uses `findings`), `rag_api/app.py` (`GET /overview`), `eval/showcase.py` (embed overview instead of readme), `web/app.js` (project view renders overview), `tests/test_showcase.py`, `tests/test_app.py`.

**Interfaces:**
- `findings.worked_examples(results, gold) -> list[dict]` — one round-1 question per input type (prefer one where methods disagree on Hit@1, else the first), each `{id, input_type, question, gold_pages, reference, case_id, methods: {m: {"top": [page_nos ≤3], "rank": int|None, "score": float|None}}}`.
- `findings.page_reference_mismatches(results, gold) -> list[dict]` — questions whose text matches `r"\bpage\s+(\d+)"` (case-insensitive) with N not in `gold_pages`: `{id, mentioned: N, gold_pages, ranks: {m: rank|None}}`.
- `overview.build_overview(results: list[dict] | None, gold: dict | None, models: list[ModelSpec], textless: dict) -> str` — HTML fragment (no `<html>`), sections in order: purpose; highlights (best overall Hit@1 method + value, cheapest method + tokens, the RRF finding sentence when present); diagrams (system, methods, ingest); models table; results (Hit@1 chart, input-token chart) or "No evaluation results yet"; worked examples (per example: question, gold, a 3-column mini table of top pages with gold bold and outcome, link `#case=<id>`); findings & limitations (RRF; page references from `page_reference_mismatches`, worded: "Question g01 refers to “Page 5” but the evidence is PDF page 4: printed page numbers differ from PDF page order, and vectors carry no page numbers, so the reference does not guide retrieval. Page metadata (file, page number) is stored and shown with every hit."); how to use this page (live: New chat, drop files on the right, ask with text and/or an image, open Report; showcase: read-only, open eval cases, Show all).
- Report: Discussion gains "4.x Worked examples" and the page-reference paragraph (same helpers; en + zh), Limitations mentions page references.
- `GET /overview` → `text/html` fragment built from `EVAL_DIR` files (results optional).
- Showcase embeds `overview` (string) instead of `readme`; `source.overview()` replaces `source.readme()`; project view inserts it with `DOMPurify.sanitize(html, {USE_PROFILES: {html: true, svg: true}})`.

- [ ] **Step 1: Failing tests** `tests/test_overview.py`: `test_sections_in_order`; `test_no_results_yet` (Review Focus 3: `build_overview(None, None, …)` contains `No evaluation results yet` and still the three diagram titles and the models table); `test_worked_examples_one_per_type`; `test_page_reference_mismatch` (question "How many … in Page 5?" with gold [4] → listed with mentioned 5); `test_example_links_to_case` (`href="#case=`). `tests/test_app.py::test_overview_endpoint` (200, contains `How to use this page`). `tests/test_showcase.py` updated: embedded `overview` present, no `readme` key. `tests/test_report.py::test_report_mentions_page_reference_limit` (fixture question mentions page 5, gold [4] → report text contains `Page 5` and `PDF page 4`).
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS; full suite; restart rag-api; screenshot `#project` live and in the rebuilt showcase. **Step 5:** Commit `feat: data-driven overview page with worked examples and page-number limitation`.

### Task 4: Light and dark themes

**Files:** Modify `web/style.css`, `web/index.html`, `web/app.js`, `eval/figures.py` (none: diagrams stay light cards), `tests/test_web.py`.

**Interfaces:** `<html data-theme="light|dark">`; CSS defines both variable sets (`:root[data-theme=light]`, `:root[data-theme=dark]`) incl. `--text-c/--image-c/--mix-c` per theme; an inline script in `<head>` sets `data-theme` from `localStorage.theme` or `matchMedia('(prefers-color-scheme: dark)')` before first paint; toggle button `#theme-toggle` (☀/☾ with `title`) in the left sidebar header stores the choice. Report iframe and diagram cards keep a white background in both themes.

- [ ] **Step 1: Failing tests** in `tests/test_web.py`: `test_both_themes_defined` (CSS contains `[data-theme=light]` and `[data-theme=dark]` blocks each defining `--bg`, `--ink`, `--text-c`, `--image-c`, `--mix-c` with the validated colours); `test_theme_persisted` (Review Focus 4: `index.html` head script reads `localStorage` before `prefers-color-scheme`; `app.js` writes `localStorage.setItem("theme"`); `test_theme_toggle_present` (`id="theme-toggle"`).
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS; screenshots of a session in both themes (live), check contrast of muted text and borders in light mode. **Step 5:** Commit `feat: light and dark themes`.

### Task 5: README (en + zh-TW), regenerate artifacts

**Files:** Modify `README.md`, `README.zh-TW.md`; regenerate `docs/figures/*.svg`, `data/eval/report*.html`, `docs/index.html`; create `tests/test_docs.py`.

- [ ] **Step 1: Failing test** `tests/test_docs.py` (Review Focus 5): both READMEs reference `docs/figures/system.svg`, `methods.svg`, `ingest.svg`, the files exist; no ```` ```mermaid ```` in either; both mention `GEN_MODEL` and `LLM_ACCESS_LABEL`; both mention the page-number limitation (`Page 5` and `PDF page 4`).
- [ ] **Step 2:** FAIL. **Step 3:** Update both READMEs: replace the mermaid diagram with the three images (§2 system, §3 ingest and methods), add "Choosing models" under Configuration (the six vars, examples, restart command), Results gains the page-number limitation, §4 data model lists `size_bytes, status, progress, error`, version line `v0.3`, Quick start mentions `python -m eval.figures`; demo wrap-up mentions the overview page and the theme toggle.
- [ ] **Step 4:** Regenerate figures, reports, showcase; PASS; full suite; `git grep -il` for the provider name (ignore matches inside base64 in `docs/index.html` after checking context). **Step 5:** Commit `docs: README v0.3 with diagrams, model configuration and limitations`.
