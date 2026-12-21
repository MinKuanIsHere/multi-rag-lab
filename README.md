# multi-rag-lab

[繁體中文](README.zh-TW.md)

A self-hosted web platform for comparing retrieval strategies. Upload a PDF, an HTML file or a URL, then ask with text, an image, or both. **Text RAG, image RAG and mixed RAG answer side by side**, streaming every step with its tool and timing. A small evaluation on a public dataset measures how the three differ.

> v0.1 (2026-12-21). See [Quick start](#quick-start). The implementation plan is in [docs/superpowers/plans/](docs/superpowers/plans/2026-12-21-multi-rag-lab.md).

## Contents

- [Goals](#goals)
- [1. Terms](#1-terms)
- [2. Architecture](#2-architecture)
- [3. Pipelines](#3-pipelines)
- [4. Data model](#4-data-model)
- [5. Frontend](#5-frontend)
- [6. Experiment design](#6-experiment-design)
- [7. Data](#7-data)
- [8. Technical decisions](#8-technical-decisions)
- [9. Acceptance criteria](#9-acceptance-criteria)
- [10. Risks](#10-risks)
- [Quick start](#quick-start)
- [Demo script](#demo-script)
- [Configuration](#configuration)
- [Data sources and licences](#data-sources-and-licences)

---

## Goals

### Why

- **Portfolio**: a screen-recorded demo of an agent platform combined with several RAG strategies, and how they compare.
- **Personal research**: with a small but credible dataset, find out what each strategy is good at, and what it costs, when someone uploads a document and asks about it.

### Research questions

1. For **text questions**, **image questions** (search by image) and **text + image questions**, how good is each method's retrieval (Hit@k, MRR) and how correct are its answers?
2. What does each method cost in parsing/indexing time, retrieval time, generation time and tokens?

### In scope

- A web frontend: case history on the left (at least 3), the three methods in three columns, streamed steps and timings, and file management.
- Cases are isolated from each other (files and indices). Follow-up questions within a case are allowed. Each question is retrieved independently.
- Answers show the screenshots of the pages they found, not only text.
- The RAG service is decoupled from the frontend: it serves HTTP (frontend, evaluation) and MCP (any agent).
- LiteLLM is the gateway for every model call; its UI shows tokens, latency and calls.
- A one-command evaluation on a MMLongBench-Doc subset plus generated image questions, producing `report.html`.
- Any case exports to a single HTML file that replays offline, for the portfolio.
- Bonus: the same MCP server used from Hermes Desktop.

### Out of scope (this version)

- A free-form agent that decides how often to search or rewrites queries. Demo and evaluation both use a fixed pipeline.
- Cropping single figures out of pages. The unit returned is a whole page screenshot.
- Large datasets, fine-tuning, multiple users or login, production deployment.
- Evaluating HTML/URL input (demo only).

### Counts as failure even if it works

- The methods use different generation models, a different k, or different data, so the comparison is unfair.
- The evaluation and the demo run different code paths, so the numbers do not describe the demo system.
- API keys, private endpoint details or dataset PDFs (CC BY-NC) get committed.

### What success looks like

- A ~3-minute recording: three cases, one per input type, three columns streaming results with page screenshots.
- A `report.html` with accuracy and efficiency per method × input type, and per-question detail.
- LiteLLM UI filtered by method / stage, showing calls and tokens.
- Case demo HTML files that open offline.

---

## 1. Terms

| Term | Meaning |
|---|---|
| **Case** | A set of uploaded files plus the questions about them. The isolation unit: no case can see another case's files, pages or index. |
| **Method** | `text` (text RAG), `image` (image RAG), `mix` (mixed RAG). |
| **Turn** | One question in a case (text, image or both). Every turn runs all three methods. |
| **Step** | One step of the fixed pipeline (render, extract, embed, caption, retrieve, generate…), each with its own timing and tokens. |
| **Page** | The unit of retrieval and evaluation: one PDF page; for HTML/URL, one vertical screenshot tile. |

---

## 2. Architecture

### 2.1 Diagram

```mermaid
flowchart LR
  subgraph Clients
    UI[Web UI<br/>left: cases / centre: 3 columns]
    EVAL[eval scripts]
    HERMES[Hermes Desktop<br/>bonus]
  end

  subgraph core["rag-api + mcp (one image, two containers)"]
    HTTP[HTTP + SSE API :8000]
    MCP[MCP server :8001]
    CORE[RAG core<br/>ingest / 3 pipelines]
    DB[(SQLite<br/>cases / turns / events)]
    FS[(data/cases/&lt;id&gt;/<br/>files, page images, indices)]
  end

  LLM[LiteLLM proxy + Postgres :4000<br/>UI: tokens / latency / calls]
  API[LLM API, OpenAI-compatible<br/>bge-m3, Qwen4 generation, gpt-oss judge]
  IMGEMB[OpenRouter<br/>voyage-multimodal-3.5]

  UI -- HTTP/SSE --> HTTP
  EVAL -- HTTP/SSE --> HTTP
  HERMES -- MCP --> MCP
  HTTP --> CORE
  MCP --> CORE
  CORE --> DB
  CORE --> FS
  CORE -- every model call<br/>tagged method/stage/case --> LLM
  LLM --> API
  LLM --> IMGEMB
```

### 2.2 Components

| Component | Does | Does not |
|---|---|---|
| **Web UI** | Case management, upload, questions, three streaming columns, history, export | Call models directly |
| **rag-api** | All logic: ingest, three pipelines, storage, SSE streaming | Run an agent loop (pipeline is fixed) |
| **mcp** | The same core exposed as MCP tools (`create_case`, `ingest`, `ask`) | — |
| **LiteLLM** | Single model gateway; records tokens, latency and metadata per call; admin UI | — |
| **Image embedding** | OpenRouter `voyage-multimodal-3.5`: page screenshots and query images to vectors | — |
| **eval scripts** | Goldset → create cases, upload, ask over HTTP → score → `report.html` | Take any shortcut the UI does not |
| **Hermes Desktop** (bonus) | Calls the same core through MCP | — |

**Decoupling**: the frontend only talks HTTP/SSE and agents only talk MCP. Changing either does not change the core.

### 2.3 Deployment (docker compose)

```
services:
  rag-api      # FastAPI: HTTP+SSE and the static frontend (:8000)
  mcp          # MCP server over the same code and data, streamable HTTP (:8001/mcp)
  litellm      # LiteLLM proxy with model aliases gen / judge / text-embed / img-embed (:4000)
  postgres     # LiteLLM spend logs and UI data
```
- The frontend is static files served by rag-api.
- `data/` is a mounted volume and survives restarts.
- Keys and endpoints live only in `.env` (git-ignored); see [Configuration](#configuration).
- Ports are published on 127.0.0.1 only: the services have no authentication and spend API tokens.

---

## 3. Pipelines

### 3.1 Ingest (once per upload, shared by all three methods)

```
PDF ──┬─ PixelRAG render_pdf (poppler, 200 DPI) ── one image per page ── image embedding ──▶ page-image index (FAISS)
      └─ poppler pdftotext (per page) ── chunks (with page number) ── bge-m3 ─────────────▶ text index (FAISS)

HTML/URL (demo only, not evaluated)
      ├─ PixelRAG pixelshot (Chromium) ── vertical tiles ── image embedding ──▶ page-image index
      └─ pixelshot --extract-text (whole-page innerText) ── chunks ── bge-m3 ──▶ text index
```
- PDF: one page = one retrieval unit (PixelRAG does not split PDF pages), matching MMLongBench `evidence_pages`.
- PDF text comes from poppler `pdftotext` (PixelRAG does not extract PDF text; poppler is already its dependency).
- HTML/URL: the unit is a tile and the text is one block for the whole page, so text hits cannot be mapped to tiles. **Not evaluated.**
- Every sub-step is a Step with timing and tokens, streamed to the UI.

### 3.2 Query (each turn × each method)

| Step | text | image | mix |
|---|---|---|---|
| Query has an image | `caption`: the VLM describes the query image; appended to the question | the image is used directly (multimodal embedding takes text + image) | both, as left and right |
| `embed_query` | bge-m3 | image embedding model | both |
| `retrieve` | top chunks → their pages (deduplicated, order kept) | top pages | **RRF** fusion of both page rankings |
| `generate` | VLM, context = chunk text | VLM, context = page screenshots | VLM, context = page screenshots + page text |

**Fairness (same for all three columns)**: same generation model, same prompt template, same k (3 pages to the generator, 5 ranked for metrics), temperature 0, same ingest output.

**Follow-ups**: each turn is retrieved and generated independently; earlier answers are not added to the context. Turns in a case do not affect each other, so the evaluation asks all questions about one document in one case.

### 3.3 Streaming events (SSE)

One SSE stream per turn; events of the three methods interleave and each carries `method`:

```json
{"type":"step_start","method":"image","step":"retrieve"}
{"type":"step_end","method":"image","step":"retrieve","ms":35,"tokens":{"in":0,"out":0}}
{"type":"retrieval","method":"image","pages":[{"page_id":12,"page_no":2,"score":0.81,"thumb":"/cases/7/pages/12.jpg"}]}
{"type":"token","method":"image","delta":"Page 2"}
{"type":"done","method":"image","total_ms":4120,"tokens":{"in":1913,"out":210},"llm_calls":3}
{"type":"error","method":"text","step":"generate","message":"..."}
```
- A failure in one column does not affect the others.
- A turn runs as a background task that appends events to SQLite; the SSE stream, history and export all read that log. Closing the browser does not stop a turn, and a reconnect resumes from `Last-Event-ID`.

---

## 4. Data model

```
cases   (id, title, source: ui|eval|mcp, created_at)
files   (id, case_id, name, kind: pdf|html|url, origin, pages, ingest_ms, created_at)
pages   (id, case_id, file_id, page_no, image_path, text)
chunks  (id, case_id, page_id, text)
turns   (id, case_id, idx, query_text, query_image_path, created_at)
events  (turn_id, seq, t_ms, json)
results (turn_id, method, answer, retrieved_pages_json, tokens_in, tokens_out, total_ms, error)
```
- Vector indices live in `data/cases/<id>/`. **A search only opens that case's index files**: this is how isolation is guaranteed.
- Deleting a file rebuilds the case index; deleting a case removes its directory and rows.

---

## 5. Frontend

### 5.1 Layout

```
┌────────────┬──────────────────────────────────────────────────────────────┐
│ Cases  [+] │ PixelRAG paper  [pixelrag.pdf ×] [+ Upload] [+ URL] [Export] │
│────────────│──────────────────────────────────────────────────────────────│
│ ● #3 arch  │ Q1: find the architecture diagram  🖼 diagram.png             │
│ ○ #2 table ├────────────────────┬────────────────────┬────────────────────┤
│ ○ #1 test  │ Text RAG           │ Image RAG          │ Mixed RAG          │
│ ○ eval …   │ ✓ caption   1.5s   │ ✓ embed_query 0.4s │ ✓ caption   1.4s   │
│            │ ✓ embed_query 0.3s │ ✓ retrieve  30ms   │ ✓ embed_query 0.5s │
│            │ ✓ retrieve  40ms   │   [p.2][p.3][p.7]  │ ✓ retrieve  70ms   │
│            │   [p.5][p.3][p.2]  │ ⟳ generate…        │   [p.2][p.5][p.3]  │
│            │ ✓ generate  2.1s   │ Page 2 shows the▌  │ ✓ generate  3.0s   │
│            │ Page 5 describes…  │                    │ The diagram is on… │
│            │ 812↑ 210↓ tok 4.0s │                    │ 2.2k↑ 240↓ tok 5.1s│
├────────────┴────────────────────┴────────────────────┴────────────────────┤
│            [Ask a question…]                          [📎 Image] [Send]    │
└───────────────────────────────────────────────────────────────────────────┘
```

### 5.2 Behaviour

| Area | Behaviour |
|---|---|
| Case list | Newest first; `+` creates a case; evaluation cases are tagged `eval`; clicking replays the stored events of that case. |
| File bar | Upload PDF/HTML or add a URL; shows ingest pages and time; `×` deletes a file; Export downloads the case as HTML. |
| Columns | Fixed order text / image / mix. Each: steps (tool + time, ⟳ while running) → page thumbnails (click to enlarge) → streamed answer → tokens and total time. |
| Follow-ups | New turns append below; the three columns continue. |
| Input | Text box plus image attachment; either or both. |

Plain HTML + JS + SSE, no build step.

### 5.3 Static demo export

- Any case exports to **one HTML file** (`case-<id>.html`): same layout and styles, with events and page thumbnails embedded, so it opens without a server.
- It replays the stream with the recorded timing ("Show all" skips ahead), suitable for GitHub Pages.
- The renderer only consumes an event array: from SSE when live, from embedded JSON when offline. Same code.
- Evaluation cases contain MMLongBench page images (CC BY-NC): credit the source when publishing.

---

## 6. Experiment design

### 6.1 Variables

| Kind | What |
|---|---|
| Independent | method (text / image / mix) × input type (text / image / text+image) |
| Controlled | generation model, prompt template, k, temperature 0, render DPI, same ingest output |
| Dependent | see 6.2 |

### 6.2 Metrics

| Metric | Definition |
|---|---|
| **Hit@k** (k = 1, 3, 5) | 1 if any gold page is in the top-k retrieved pages, else 0; averaged. Text RAG uses the pages of its chunks, deduplicated. |
| **MRR** | Reciprocal rank of the first gold page; 0 if missed; averaged. |
| **Answer score** | Official MMLongBench-Doc rules (`eval_score.py`: Int equality, Float 1% tolerance, Str ANLS ≥ 0.5, List per item). The judge LLM first extracts a short answer (official prompt). Image-only questions have no reference answer and are not scored on this. |
| **Latency** | Per-step time, retrieval time, generation time, total turn time; ingest time per document. |
| **Cost** | Input/output tokens and LLM calls per turn. |

### 6.3 Runs

- One evaluation case per document (ingested once); each question is a turn. 10 questions × 3 methods = 30 results per round.
- Latency depends on the network, so the whole set runs **3 rounds** and medians are reported; accuracy comes from round 1 (temperature 0).
- The judge is from a different model family than the generator (generation `Qwen4-35B-A3B`, judge `gpt-oss-120b`).

### 6.4 Report

`data/eval/report.html` (English) and `data/eval/report.zh-TW.html` (Traditional Chinese):
1. Accuracy: Hit@1/3/5, MRR and answer score per method × input type.
2. Efficiency: median step times and tokens per method; ingest times.
3. Per-question detail: question, gold page, each method's top 5 (hits marked), answer and score, link to the case in the UI.
4. Limitations: small sample, a case study, no significance claims.

---

## 7. Data

### 7.1 MMLongBench-Doc (text questions)

- HF `yubo2333/MMLongBench-Doc`; GitHub `mayubo2333/MMLongBench-Doc`. 135 PDFs, 1,091 questions, each with `evidence_pages`, `evidence_sources`, `answer`, `answer_format`. All documents and questions are in English.
- Licence: data **CC BY-NC 4.0** (research). **Downloaded by script, never committed.**

### 7.2 Selection

1. **3 documents of ≤ 20 pages** with charts or figures (relaxed to ≤ 40 if needed).
2. No `Not answerable` questions and no multi-page evidence.
3. 4 text questions: 2 with Figure/Chart/Table evidence, 2 pure-text.

### 7.3 Generated image questions

- **3 image-only**: the largest embedded image (≥ 200×200 px) on an evidence page, extracted with poppler `pdfimages`; the gold page is that page. Scored on Hit@k and MRR only.
- **3 text + image**: a Figure/Chart question plus the image from its evidence page; gold page and answer from the original question.
- Soft masks and near-uniform images are skipped; one query image per page.
- Output: `data/eval/goldset.jsonl`, spot-checked by hand.

### 7.4 Goldset format

```json
{"id":"g01","doc_id":"xxx.pdf","input_type":"text|image|text+image",
 "question":"...", "query_image":"queries/q01.png",
 "gold_pages":[3], "answer":"18.29%", "answer_format":"Float", "source":"mmlongbench|generated"}
```

---

## 8. Technical decisions

| Item | Decision |
|---|---|
| Image embedding | **OpenRouter `mongodb/voyage-multimodal-3.5`** (1024-d). Each `input` item is `{"content":[{"type":"image_url",...},{"type":"text",...}]}`. Probed 2026-12-21: red/blue squares land closer to the matching colour words, so the image is really read; bare `image_url` and Voyage's native `image_base64` return 400. Alternatives: `cohere/embed-v4`, `google/gemini-embedding-2`. **Local PixelRAG embedding is not feasible on this machine** (measured): `Qwen3-VL-Embedding-2B` in bf16 on an i5-13500H CPU peaks at 4.5 GB RAM and takes **~310 s per page** (no bf16 hardware); float32 needs ~9 GB, more than WSL's 7.6 GB. The LLM API has no image embedding model (its embedding models embed the base64 string as text). No fine-tuning (no GPU, and it would contaminate the evaluation). |
| Generation (VLM) | `Qwen4-35B-A3B` for all three columns, thinking off (`enable_thinking: false`); verified to read images. |
| Judge | `gpt-oss-120b` (different family from the generator). |
| Text embedding | `bge-m3` (1024-d). |
| PDF rendering | PixelRAG `render_pdf` (poppler, 200 DPI, one JPEG per page). |
| PDF text | poppler `pdftotext`, per page. |
| HTML/URL | PixelRAG `pixelshot` (Chromium); demo only. |
| Vector store | FAISS (same library as PixelRAG), `IndexFlatIP` (exact). PixelRAG's default IVF index is built for millions of vectors and can miss results on <100. |
| Frontend | Plain HTML + JS + SSE, no build step; the same page is the offline export. |
| Backend | Python 3.12 + FastAPI; MCP with the official Python SDK 2.x (`MCPServer`); PixelRAG pinned to GitHub commit `3991036` (the 0.4.0 wheel lacks `pixelshot --extract-text`). |
| Limits | ≤ 60 pages per PDF (413 above); query images ≤ 25 MP; 5 pages retrieved (for Hit@5/MRR), 3 sent to the generator. |

### Verified facts (2026-12-21)

- LLM API: text embeddings work; several models read images and support tool calling.
- Live smoke through LiteLLM: generation reads images with thinking off; text and multimodal embeddings return 1024-d vectors; judge answers; spend logs carry the `method:`/`stage:`/`case:` tags with tokens and duration.
- Machine: WSL with 7.6 GB RAM (Windows host 15.7 GB), no GPU, 16 cores, docker compose.

---

## 9. Acceptance criteria

**Features**

1. Create a case and upload a PDF, an HTML file or a URL; files are listed and can be deleted, after which they are no longer retrieved.
2. **Case isolation**: an automated test proves a question in case B never retrieves a page of case A.
3. All three input kinds (text, image, text + image) can be sent and all three columns answer.
4. Streaming: every step shows its tool and time (with a running state); the answer streams token by token; one failing column does not affect the others.
5. Answers show top-k page thumbnails (click to enlarge) plus text; follow-ups are allowed and retrieved independently.
6. The case list holds at least 3 cases and survives a page reload or service restart; clicking one replays it fully (no model calls).

**Evaluation**

7. A goldset of ~10 questions (4 text, 3 image, 3 text + image), each with gold pages; reference answers for the non-image ones.
8. One command runs 10 questions × 3 methods through the same HTTP API as the UI, 3 rounds for latency, and produces `report.html` with Hit@1/3/5, MRR, answer score, median step latency and tokens per method × input type.
9. Evaluation cases (one per document) appear in the case list and can be opened question by question.

**Observability and demo**

10. LiteLLM UI filters calls by `method` and `stage`, with tokens and latency.
11. A demo script: three cases, one per input type, about 3 minutes.
12. Any case exports to one HTML file that replays offline with thumbnails.

**Bonus**

13. Hermes Desktop creates a case, ingests and asks through MCP against the same core.

---

## 10. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| OpenRouter or Voyage outage | image / mix columns fail | Image embedding is one function call; switch to an alternative model (index rebuild needed). |
| LLM API latency varies | latency comparison is noisy | Median of 3 rounds; reported as end-to-end API latency. |
| Too few short MMLongBench PDFs | selection rules must relax | Relax to ≤ 40 pages; report ingest time honestly. |
| Only 10 questions | no statistical significance | Reported as a case study with per-question detail. |
| LiteLLM cannot forward OpenRouter multimodal embeddings | those calls are missing from the LiteLLM UI | `IMG_EMBED_DIRECT=1` calls OpenRouter directly; rag-api records tokens and time itself. Verified not needed on 2026-12-21. |

---

## Quick start

Requires Docker with compose. The first image build takes about 10 minutes (Chromium and poppler).

```bash
cp env.sample .env              # fill in the four variables, see Configuration
python3 -c "import secrets; print('sk-' + secrets.token_hex(24))"   # a LITELLM_MASTER_KEY

docker compose up -d            # rag-api :8000, mcp :8001, litellm :4000, postgres
docker compose run --rm rag-api python -m rag_api.smoke   # real calls to every model; continue only if all PASS
```

If port 8000 is taken, choose another host port: `RAG_API_PORT=8080 docker compose up -d`.

| What | URL |
|---|---|
| Platform | http://localhost:8000 |
| LiteLLM UI (tokens, latency, calls; filter by tag `method:image`, `stage:generate`, …) | http://localhost:4000/ui (user `admin`, password = `LITELLM_MASTER_KEY`) |
| MCP (Hermes and other agents) | http://localhost:8001/mcp |

**Tests** (no API keys needed; they use a fake gateway):

```bash
docker compose run --rm --no-deps rag-api pytest -q
```

**Evaluation**:

```bash
docker compose run --rm --no-deps rag-api python -m eval.goldset          # downloads the MMLongBench subset -> data/eval/goldset.jsonl
docker compose run --rm rag-api python -m eval.run_eval --base http://rag-api:8000 --rounds 3
docker compose run --rm --no-deps rag-api python -m eval.report           # -> data/eval/report.html and report.zh-TW.html
```

Evaluation cases appear in the platform's case list tagged `eval`.

**Viewing the HTML outputs**: `report.html`, `report.zh-TW.html` and exported `case-<id>.html` files are self-contained; open them directly in a browser, no server needed. From WSL: `explorer.exe data/eval/report.html`, or open `\\wsl$\<distro>\<path>\data\eval\report.html` in Windows.

**Hermes (bonus)**: `hermes mcp add` with URL `http://localhost:8001/mcp`. The MCP `ingest` / `ask` tools only read files under `data/uploads/` (or http(s) URLs), so copy PDFs there first.

`data/` is written by the container as root; clear it with `docker compose run --rm --no-deps rag-api rm -rf data/cases data/rag.db`.

---

## Demo script

About 3 minutes. Run `docker compose up -d` beforehand and check that the smoke test passes.

1. **Text question (~1 min)**: `+` to create the case "PixelRAG paper" → upload the PixelRAG paper PDF (the page count and ingest time appear) → ask "Where is the PixelRAG architecture diagram? Describe its flow." The three columns stream steps and timings; compare the page thumbnails each found, and enlarge one.
2. **Search by image (~1 min)**: same case, no text, attach a screenshot of the architecture diagram and send. Text RAG first has to `caption` the image into words; image RAG searches with the image itself.
3. **Text + image (~40 s)**: attach the same image and ask "Which model does the embedding step in this figure use?"; look at mixed RAG's RRF fusion.
4. **Wrap-up (~20 s)**: switch to the LiteLLM UI, filter by tag `method:image` to show tokens and latency of those calls; back on the platform, click Export HTML and open the offline file to show the replay.

---

## Configuration

Copy `env.sample` to `.env` and fill in:

| Variable | Meaning |
|---|---|
| `LLM_API_BASE` | OpenAI-compatible LLM API endpoint (including `/v1`) |
| `LLM_API_KEY` | Key for that endpoint |
| `OPENROUTER_API_KEY` | OpenRouter key (image embedding) |
| `LITELLM_MASTER_KEY` | LiteLLM proxy admin key; any long random string starting with `sk-` |

`.env` is git-ignored. Optional: `IMG_EMBED_DIRECT=1` makes rag-api call OpenRouter directly for image embeddings (those calls then do not appear in the LiteLLM UI); `RAG_API_PORT` changes the platform's host port.

## Data sources and licences

- Evaluation data: **MMLongBench-Doc** (Ma et al., NeurIPS 2024 Datasets and Benchmarks), CC BY-NC 4.0, research use only. This repo does not include its PDFs; a script downloads them.
- Answer scoring ported from MMLongBench-Doc `eval/eval_score.py` (Apache-2.0).
- Image RAG reference: **PixelRAG** (StarTrail-org/PixelRAG), Apache-2.0.
- The original requirements (in Chinese) are in the appendix of [README.zh-TW.md](README.zh-TW.md).
