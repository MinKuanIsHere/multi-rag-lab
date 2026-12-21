# v3: configurable models, shared diagrams, overview page, light/dark — design

Date: 2026-12-22. Status: approved by the user in conversation. Extends [2026-12-21-ui-v2-and-report-design.md](2026-12-21-ui-v2-and-report-design.md); where they differ, this document wins.

## Decisions

### Models are configuration, not code
- `.env` / `env.sample` gain `GEN_MODEL`, `JUDGE_MODEL`, `TEXT_EMBED_MODEL`, `IMG_EMBED_MODEL` (LiteLLM model strings, e.g. `openai/Qwen4-35B-A3B`, `openrouter/mongodb/voyage-multimodal-3.5`).
- How the models are accessed is **not** configuration: the report text simply describes it — the three LLM-API models run on "H100 with vLLM", the image embedding model is reached through "OpenRouter API" (fixed strings in the report/overview).
- `litellm/config.yaml` reads them (`os.environ/…`); docker-compose passes defaults so an existing `.env` keeps working.
- The report, the overview page and the methods diagram show the configured model names (provider prefix removed). README explains how to change models.

### Three diagrams, one source
- `eval/figures.py` draws three SVGs: **system** (browser UI, rag-api, mcp, SQLite/FAISS, LiteLLM + Postgres, model endpoints, which talks to which), **methods** (how text, image and mixed RAG differ per step, with the model used at each step), **ingest** (PDF and HTML/URL → page images + page text → chunks → indices).
- `python -m eval.figures` writes them to `docs/figures/{system,methods,ingest}.svg` (committed). README (en and zh-TW) shows them as images; the report and the overview page inline the same SVG strings. Mermaid is removed (README and vendor).

### "multi-rag-lab" page becomes an overview (highlights)
Generated from the data (works before an evaluation too, minus the results parts): purpose in three lines; headline numbers; the three diagrams; models table; result charts (Hit@1 by input type, input tokens); **worked examples** — one evaluation question per input type showing what each method retrieved (top 3 pages, gold marked) and the outcome, linking to the case; findings and limitations (RRF on text-less pages; **page-number references**); "How to use this page" (live vs showcase). English. Served at `/overview`; embedded in the showcase.

### Page numbers: a documented limitation, not a feature
No page-aware retrieval. The report (Discussion/Limitations), the overview and the README state, computed from the data: questions that mention "page N" where N is not the gold PDF page (printed page labels differ from PDF page order — e.g. g01 asks about "Page 5", evidence is PDF page 4) and how each method ranked the gold page; and that vectors carry no page numbers, so a "page N" reference is not used for retrieval even though page metadata (file, page number) is stored and shown.

### Light and dark
- The app supports both, defaulting to the system preference, with a toggle in the left sidebar header remembered in `localStorage`. Method colours use the validated light steps (`#257de0 / #f47230 / #00b894`) and dark steps (`#338ced / #e76624 / #00a888`). The report stays light (paper layout). The showcase gets the same toggle.

### Housekeeping from the last review
README data model lists the new `files` columns; version line updated.

## Out of scope
Page-aware retrieval, theming the report, translating diagrams.
