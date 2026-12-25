# multi-rag-lab — design notes

[繁體中文](design.zh-TW.md) · [Back to the README](../README.md)

A self-hosted web platform for comparing retrieval strategies. Upload a PDF, an HTML file or a URL, then ask with text, an image, or both. **Text RAG, image RAG and mixed RAG answer side by side**, streaming every step with its tool and timing. A small evaluation on a public dataset measures how the three differ.

> v0.4: every method reranks its candidates (listwise, same model for all three), questions that name a page ("page 5", "第一頁") get that page as a candidate, mixed RAG no longer buries pages without a text layer, and the evaluation grows to 100 questions on 10 PDFs. v0.3 added models set through env, shared diagrams, the overview page and light/dark themes. See [Quick start](#quick-start). Designs and implementation plans are in [docs/superpowers/](superpowers/).

## Contents

- [Goals](#goals)
- [1. Terms](#1-terms)
- [2. Pipelines](#2-pipelines)
- [3. Architecture](#3-architecture)
- [4. Data model](#4-data-model)
- [5. Frontend](#5-frontend)
- [6. Experiment design](#6-experiment-design)
- [7. Data](#7-data)
- [8. Technical decisions](#8-technical-decisions)
- [9. Acceptance criteria](#9-acceptance-criteria)
- [10. Risks](#10-risks)
- [Results](#results)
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
3. How much do page references and a listwise rerank change each method's retrieval?

### In scope

- A web frontend in the style of Open WebUI: overview page, report and session history on the left, the three methods in three columns, streamed steps and timings, and a per-session file panel on the right.
- Every method retrieves 10 candidates, adds pages the question names ("page 5", "第一頁") and reranks them with the generator model before answering.
- Cases are isolated from each other (files and indices). Follow-up questions within a case are allowed. Each question is retrieved independently.
- Answers show the screenshots of the pages they found, not only text.
- The RAG service is decoupled from the frontend: it serves HTTP (frontend, evaluation) and MCP (any agent).
- LiteLLM is the gateway for every model call; its UI shows tokens, latency and calls.
- A one-command evaluation on a MMLongBench-Doc subset plus generated image questions, producing `report.html`.
- A read-only single-file showcase of the project, report and evaluation cases for GitHub Pages.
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

## 2. Pipelines

![Retrieval pipeline: offline, an upload becomes a text index and an image index; online, each method searches its own index for every question, then adds pages named in the question, reranks and answers](figures/pipeline.svg)

### 2.1 Ingest (once per upload, shared by all three methods)

- PDF: one page = one retrieval unit (PixelRAG does not split PDF pages), matching MMLongBench `evidence_pages`.
- PDF text comes from poppler `pdftotext` (PixelRAG does not extract PDF text; poppler is already its dependency).
- HTML/URL: the unit is a tile and the text is one block for the whole page, so text hits cannot be mapped to tiles. **Not evaluated.**
- Every sub-step is a Step with timing and tokens, streamed to the UI.

### 2.2 Query (each turn × each method)

Each method searches only its own index, whatever the input type:

| | text input | image input | text + image input |
|---|---|---|---|
| **Text RAG** (text index) | question → text embedding | caption of the image (generator) → text embedding; the image never reaches the text index | question + caption → text embedding |
| **Image RAG** (image index) | question → multimodal embedding, compared with page images | image → multimodal embedding | question and image → one multimodal embedding |
| **Mixed RAG** (both indexes) | both of the above, fused by RRF | caption for the text side, image for the image side, fused | both of the above, fused by RRF |

Step by step:

| Step | text | image | mix |
|---|---|---|---|
| Query has an image | `caption`: the VLM describes the query image; appended to the question | the image is used directly (multimodal embedding takes text + image) | both, as left and right |
| `embed_query` | bge-m3 | image embedding model | both |
| `retrieve` | top chunks → their pages, 10 candidates | top 10 pages | **RRF** of both page rankings (top 20 each); a page with no text layer (< 50 characters) keeps its image rank for the missing text term |
| page references | pages the question names ("page 5", "p. 5", "slide 5", "第五頁") are put first among the candidates: PDF page N of every PDF in the session, and pages whose header or footer prints N (a two-page spread prints two numbers) | same | same |
| `rerank` | the generator model orders the 10 candidates in one call, seeing their **text** | … seeing their **images** | … seeing **images + text** |
| `generate` | VLM, context = top-3 page text | VLM, context = top-3 page screenshots | VLM, context = top-3 screenshots + page text |

**Fairness (same for all three columns)**: same generation model, same reranker (the generation model), same prompt templates, same candidate count (`RERANK_N = 10`), same k (3 pages to the generator, 5 ranked for metrics), temperature 0, same ingest output. Each method's reranker sees only its own modality; candidates are labelled `[candidate i]`, never by page number.

**Why page references are a rule, not retrieval**: vectors carry no page numbers, so "解析第一頁" embeds to nothing in particular. The rule only adds candidates; rerank still decides their order. Printed numbers matter: question d01-q01 asks about "Page 5", and the evidence is PDF page 4, a two-page spread that prints 4 and 5 in its footer; the rule adds both PDF page 5 and PDF page 4.

**Follow-ups**: each turn is retrieved and generated independently; earlier answers are not added to the context. Turns in a case do not affect each other, so the evaluation asks all questions about one document in one case.

### 2.3 Streaming events (SSE)

One SSE stream per turn; events of the three methods interleave and each carries `method`:

```json
{"type":"step_start","method":"image","step":"retrieve"}
{"type":"step_end","method":"image","step":"retrieve","ms":35,"tokens":{"in":0,"out":0}}
{"type":"retrieval","method":"image","stage":"retrieve","pages":[{"page_id":12,"page_no":2,"score":0.81,"thumb":"/cases/7/pages/12.jpg"}]}
{"type":"retrieval","method":"image","stage":"page_ref","refs":[3],"pages":[...]}
{"type":"retrieval","method":"image","stage":"rerank","pages":[...]}
{"type":"rerank_fallback","method":"image"}
{"type":"token","method":"image","delta":"Page 2"}
{"type":"done","method":"image","total_ms":4120,"tokens":{"in":1913,"out":210},"llm_calls":3}
{"type":"error","method":"text","step":"generate","message":"..."}
```
- One `retrieval` event per stage (mixed RAG also sends `retrieve_plain`, the ranking before the fusion fix); the UI shows the latest. `rerank_fallback` means the reranker's reply could not be parsed and the previous order was kept.
- A failure in one column does not affect the others.
- A turn runs as a background task that appends events to SQLite; the SSE stream, history and the showcase all read that log. Closing the browser does not stop a turn, and a reconnect resumes from `Last-Event-ID`.

---

## 3. Architecture

### 3.1 Diagram

![System architecture: the tools inside rag-api, its storage, the LiteLLM proxy and the models behind it](figures/system.svg)

### 3.2 Components

| Component | Does | Does not |
|---|---|---|
| **Web UI** | Overview page, report, session history, uploads with progress, questions, three streaming columns | Call models directly |
| **rag-api** | All logic: ingest, three pipelines, storage, SSE streaming | Run an agent loop (pipeline is fixed) |
| **LiteLLM** | Single model gateway; records tokens, latency and metadata per call; admin UI | — |
| **Image embedding** | OpenRouter `voyage-multimodal-3.5`: page screenshots and query images to vectors | — |
| **eval scripts** | Goldset → create cases, upload, ask over HTTP → score → `report.html` | Take any shortcut the UI does not |
| **mcp** (bonus, not in the diagram) | The same core exposed as MCP tools (`create_case`, `ingest`, `ask`) for agents such as Hermes Desktop | — |

**Decoupling**: the frontend only talks HTTP/SSE and agents only talk MCP. Changing either does not change the core.

### 3.3 Deployment (docker compose)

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

## 4. Data model

```
cases   (id, title, source: ui|eval|mcp, created_at)
files   (id, case_id, name, kind: pdf|html|url, origin, size_bytes, pages, ingest_ms,
         status: ingesting|ready|failed, progress, error, created_at)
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

### 5.1 Layout (Open WebUI-like, light or dark)

```
┌─ left (collapsible) ─┬──────────────── centre ─────────────────┬─ right (collapsible) ─┐
│ multi-rag-lab   ◐ «  │ case_02_0e94…                 [Files «] │ Files              »  │
│ ◆ multi-rag-lab      │ 09:15  According to the chart… [text]   │ 0e94….pdf          ×  │
│ ◆ Report             │ Ground truth: p.14 · answer "21%"       │ 1.3 MB · 15 pages     │
│ [+ New chat]         │ ┌ Text RAG ─┬ Image RAG ─┬ Mixed RAG ┐  │ ready · 10.8s         │
│ History              │ │ ✓ rerank  │ ✓ rerank   │ ✓ rerank  │  │                       │
│   pixelrag-paper.pdf │ │ × not top5│ ✓ rank 1   │ ✓ rank 2  │  │ paper.pdf             │
│   case_01_… [eval]   │ │           │(retrieval:4│           │  │ … indexing 48/289     │
│   case_02_… [eval]   │ │ thumbs    │ thumbs     │ thumbs    │  │                       │
│   …                  │ └───────────┴────────────┴───────────┘  │ [Drop PDF/HTML here]  │
│                      │ (🖼) Ask about this session's docs… Send │ [Browse] [+ URL]      │
└──────────────────────┴─────────────────────────────────────────┴───────────────────────┘
```

### 5.2 Behaviour

| Area | Behaviour |
|---|---|
| Left sidebar | Collapsible. "multi-rag-lab" (the **overview page**: purpose, highlights, the three diagrams, models, result charts, worked examples, findings and limitations, how to use the page), "Report" (the academic report, English or Traditional Chinese), "+ New chat", then **History**: every session newest first; the evaluation cases carry an `eval` tag. The ◐/☀ button switches between light and dark. |
| Theme | Follows the system setting until you click the toggle; the choice is remembered (`localStorage`). Diagrams, charts and the report stay on a white card in both themes. |
| Session view | Per question: timestamp, question, query image and an input-type tag (`text`, `image`, `text-image`); three columns in fixed order text / image / mix, each with steps (tool + time, `…` while running, including `rerank`), page thumbnails after rerank (click to enlarge; pages added by a page reference carry a `page ref` mark), the answer rendered as markdown (sanitised with DOMPurify), tokens and total time. Follow-ups append below. |
| Evaluation cases | Also show a **Ground truth** box (gold pages, reference answer), per column "✓ gold at rank N" or "× gold not in top 5" (plus "(retrieval: M)" when rerank moved the gold page), a green border on the gold thumbnail, and the answer score with the judge-extracted answer. Only round 1 is shown. |
| Composer | Text and/or an image only (an image alone = search by image). |
| Right sidebar | Collapsible, sessions only: the session's files with size, pages, ingest time, and live progress while ingesting (rendering → text i/N → indexing i/N); upload PDF/HTML by button or drag-and-drop, or add a URL; failed files stay listed with their error until deleted. |
| New session title | The first question, or the first file name if a file comes first. |

Plain HTML + JS + SSE, no build step; marked and DOMPurify are vendored in `web/vendor/`.

### 5.3 Read-only showcase (GitHub Pages)

- `python -m eval.showcase` writes **one self-contained file**, `docs/index.html` (~11 MB): the same app in static mode with the overview page, both reports and the ten evaluation cases (round 1, with ground truth) embedded; thumbnails are 400 px JPEG data URIs (320 px for pages only the embedding map shows).
- Chat, upload, URL and New chat are disabled and a banner says "Read-only showcase — live chat runs locally". Opening a case replays it with the recorded timing ("Show all" skips ahead).
- Each evaluation case has two tabs: **Answers** (the replay, default) and **Embedding map** (`#case=5&tab=map`), described below.
- Live sessions are not included. Evaluation thumbnails come from MMLongBench (CC BY-NC 4.0); the banner credits the source.

**Page text given to the model.** On the Answers tab, Text RAG and Mixed RAG have a collapsed block below the thumbnails. It holds the text of the three pages the model read when it answered, in rerank order and character for character (plain text, `[p.N]` label included). During the replay it appears when the `generate` step starts.

- The block also says what the text alone does not show: pages without text, Mixed RAG pages cut to 3,000 characters, the images Mixed RAG also gets, and the caption Text RAG gets for a question with an image (not recorded, so not shown). Cases without a text layer show one sentence instead.
- The texts are rebuilt from the recorded rerank order with `answer_text` in `rag_api/pipelines.py`, the function the pipeline itself uses, and stored once per page and method.
- `python -m eval.showcase --check` runs the pipeline's answer step with a stand-in for the model, compares the messages it sends with `docs/index.html`, and exits with 1 on any difference. It calls no API and works on a temporary copy of `rag.db`.
- Live mode does not show the block.

**Embedding map.** It shows the vectors stored for the case's PDF: a dot is a chunk in the text index or a page in the image index. The two indexes are different vector spaces, so they get separate maps. The ten questions are stars; the selected one is linked to the five pages the evaluation retrieved, numbered by rank, with a ring around the correct page. A table lists the recorded similarities and the rank after rerank.

- **Source of each number**: ranks, top-5 similarities and rerank order come from the recorded events. The question vectors were not recorded, so `eval.question_vectors` embedded the questions again (once, 2026-12-25) through the same request builders as the pipelines. For questions without an image the new similarities match the record within 0.0001. With an image, the text index needs a caption, which was generated again; there the similarities differ by up to 0.05, and the page says so.
- **Layout**: `eval.embedding_map` places the dots with t-SNE (numpy, fixed seed). A star goes where the dots around it best match the question's most similar dots.
- **2D distance is not similarity**: of the 5 dots nearest to a star, 60.5% (text index, 40 questions in the 4 documents with more than 5 chunks) and 71.8% (image index, 100 questions) are among its 5 most similar. The star position is chosen to maximise this share, so it describes the drawing; it is not an independent test. With the t-SNE objective alone the shares are about 49% and 60%. The page states the numbers and says to go by rank and similarity.
- `python -m eval.embedding_map --check` compares `docs/index.html` with the database and exits with 1 on any difference.
- The tab needs `data/eval/embedding_map.json`; without it, and in live mode, it is not shown.

---

## 6. Experiment design

### 6.1 Variables

| Kind | What |
|---|---|
| Independent | method (text / image / mix) × input type (text / image / text+image); retrieval stage (retrieve → page references → rerank), recorded in the same run |
| Controlled | generation model, reranker, prompt templates, candidate count, k, temperature 0, render DPI, same ingest output |
| Dependent | see 6.2 |

### 6.2 Metrics

| Metric | Definition |
|---|---|
| **Hit@k** (k = 1, 3, 5) | 1 if any gold page is in the top-k retrieved pages, else 0; averaged. Text RAG uses the pages of its chunks, deduplicated. |
| **MRR** | Reciprocal rank of the first gold page; 0 if missed; averaged. |
| **Answer score** | Official MMLongBench-Doc rules (`eval_score.py`: Int equality, Float 1% tolerance, Str ANLS ≥ 0.5, List per item). The judge LLM first extracts a short answer (official prompt). Image-only questions ask "which page shows this image?"; the reference answer is the gold PDF page number (Int). |
| **Hit@1 per stage** | Hit@1 after retrieval, after page references and after rerank (mixed RAG also with plain RRF), from the stage rankings of the same run. |
| **Paired effect** | Text vs text+image Hit@1 and answer score over the same questions. |
| **Latency** | Per-step time, retrieval time, generation time, total turn time; ingest time per document. |
| **Cost** | Input/output tokens and LLM calls per turn. |

### 6.3 Runs

- One evaluation case per document (ingested once), titled `case_01_<document>` … `case_10_<document>`; each question is a turn. 100 questions × 3 methods = 300 results per round.
- Latency depends on the network, so the whole set runs **3 rounds** and medians are reported; accuracy comes from round 1 (temperature 0).
- The judge is from a different model family than the generator (generation `Qwen4-35B-A3B`, judge `gpt-oss-120b`).

### 6.4 Report

`data/eval/report.html` (English) and `data/eval/report.zh-TW.html` (Traditional Chinese), in academic format and marked as a personal experiment that is not peer-reviewed: structured abstract; 1 Introduction; 2 Methods (2.1 retrieval methods with Figure 1, the pipeline, and Table 2, input × method; 2.2 implementation with Figure 2, the system, and the models table with their access; dataset, design, measures, experimental settings, reproducibility); 3 Results (Tables 6–8 and inline SVG figures; 3.3 adds trade-offs of Hit@1 against tokens and time, Hit@1 per stage, Hit@k curves, tokens per correct answer, stacked step times, a per-document heat map, gold-rank distribution and the paired image effect); 4 Discussion; 5 Limitations; 6 Conclusion; How to cite; numbered references verified online; Appendix A with per-question outcomes. It is also shown inside the app under "Report".

---

## 7. Data

### 7.1 MMLongBench-Doc (text questions)

- HF `yubo2333/MMLongBench-Doc`; GitHub `mayubo2333/MMLongBench-Doc`. 135 PDFs, 1,091 questions, each with `evidence_pages`, `evidence_sources`, `answer`, `answer_format`. All documents and questions are in English.
- Licence: data **CC BY-NC 4.0** (research). **Downloaded by script, never committed.**

### 7.2 Selection

1. **10 documents of ≤ 60 pages** (the platform limit), most chart/figure questions first.
2. No `Not answerable` questions and no multi-page evidence.
3. A document qualifies when it has 3 visual questions whose evidence page has an extractable picture, a fourth question, and 3 more pages with a picture. If fewer than 10 qualify, the script stops and says so.

### 7.3 Ten questions per document (paired design)

- **4 text**: the 3 visual questions + 1 pure-text (else a 4th visual one).
- **3 text + image**: the same 3 visual questions with the largest picture of their evidence page attached; same gold page and answer, linked to their text twin by `pair`. Comparing the two isolates the effect of attaching the image.
- **3 image-only**: the largest picture of 3 other pages; the question is "which page shows this image?", the answer is that page number.
- Pictures: `pdfimages`, ≥ 200×200 px; soft masks and near-uniform images are skipped. Output: `data/eval/goldset.jsonl` and `data/eval/queries/`.

### 7.4 Goldset format

```json
{"id":"d01-q05","doc_id":"xxx.pdf","input_type":"text|image|text+image","pair":"d01-p1",
 "question":"...", "query_image":"queries/xxx-p3.png",
 "gold_pages":[3], "answer":"18.29%", "answer_format":"Float", "source":"mmlongbench|generated"}
```

---

## 8. Technical decisions

| Item | Decision |
|---|---|
| Image embedding | **OpenRouter `mongodb/voyage-multimodal-3.5`** (1024-d). Each `input` item is `{"content":[{"type":"image_url",...},{"type":"text",...}]}`. Probed 2026-12-21: red/blue squares land closer to the matching colour words, so the image is really read; bare `image_url` and Voyage's native `image_base64` return 400. Alternatives: `cohere/embed-v4`, `google/gemini-embedding-2`. **Local PixelRAG embedding is not feasible on this machine** (measured): `Qwen3-VL-Embedding-2B` in bf16 on an i5-13500H CPU peaks at 4.5 GB RAM and takes **~310 s per page** (no bf16 hardware); float32 needs ~9 GB, more than WSL's 7.6 GB. The LLM API has no image embedding model (its embedding models embed the base64 string as text). No fine-tuning (no GPU, and it would contaminate the evaluation). |
| Generation (VLM) | `Qwen4-35B-A3B` (default; see [Choosing models](#choosing-models)) for all three columns, thinking off (`enable_thinking: false`); verified to read images. |
| Judge | `gpt-oss-120b` (different family from the generator). |
| Text embedding | `bge-m3` (1024-d). |
| PDF rendering | PixelRAG `render_pdf` (poppler, 200 DPI, one JPEG per page). |
| PDF text | poppler `pdftotext`, per page. |
| HTML/URL | PixelRAG `pixelshot` (Chromium); demo only. |
| Vector store | FAISS (same library as PixelRAG), `IndexFlatIP` (exact). PixelRAG's default IVF index is built for millions of vectors and can miss results on <100. |
| Rerank | PixelRAG itself has no rerank (single-stage dense retrieval). Here every method reranks `RERANK_N = 10` candidates (`rag_api/config.py`) with the generation model in one listwise call; page images are sent at 768 px. The LLM API also offers the text cross-encoder `BGE-Reranker-V2-M3`, not used so that all three methods share one reranker. No multimodal reranker is available on either API. |
| Page references | Regex for "page / p. / pg / slide N" and "第 N 頁" (Arabic or Chinese numerals); printed numbers read from the first line's last token and the last line's first and last tokens of the page text. |
| Frontend | Plain HTML + JS + SSE, no build step; vendored marked 18.4.2 and DOMPurify 3.5.2; the same page in static mode is the showcase. Light and dark themes through CSS variables. Method colours: validated categorical slots blue / orange / aqua, with separate light and dark steps (the earlier green/orange pair failed colour-blind separation). |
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
7. Both sidebars collapse; the left one offers the overview page, the report and the session history.
8. The right sidebar lists the session's files with size, pages, ingest time and live progress; uploads return immediately and ingest in the background.
9. Every question shows a timestamp; answers render as sanitised markdown.
10. Evaluation cases show ground truth, per-method gold rank and answer score; live sessions do not.

**Evaluation**

11. A goldset of 100 questions on 10 PDFs (per document 4 text, 3 text + image paired with text, 3 image-only), each with gold pages and a reference answer (image-only: the page number).
12. One command runs 100 questions × 3 methods through the same HTTP API as the UI, 3 rounds for latency, records every retrieval stage, and produces an academic-format report (English and Traditional Chinese) with verified references.
13. Evaluation cases (one per document) appear in the History and can be opened question by question.

**Observability and demo**

14. LiteLLM UI filters calls by `method` and `stage`, with tokens and latency.
15. A demo script: three cases, one per input type, about 3 minutes.
16. A read-only single-file showcase (`docs/index.html`) opens on GitHub Pages without a backend.

**Bonus**

17. Hermes Desktop creates a case, ingests and asks through MCP against the same core.

---

## Results

The results and what they show are in the [README](../README.md#highlights); every table and figure, computed from the data, is in the [report](report.html). They are not repeated here, so this file cannot go out of date.

---

## 10. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| OpenRouter or Voyage outage | image / mix columns fail | Image embedding is one function call; switch to an alternative model (index rebuild needed). |
| LLM API latency varies | latency comparison is noisy | Median of 3 rounds; reported as end-to-end API latency. |
| Too few qualifying MMLongBench PDFs | fewer than 10 documents | Documents up to 60 pages; the goldset script stops and says how many qualified rather than relaxing silently. |
| LLM API stream stalls | a turn or a whole evaluation run hangs (one stall held a run for ~130 minutes) | Each method's run has a 180 s deadline (`METHOD_TIMEOUT_S`) and then reports an error; the evaluation writes results after every question. |
| Only 100 questions on 10 documents | small differences are not significant | Reported as a case study with per-question detail; paired design for the image effect. |
| Rerank costs tokens and time | slower, costlier answers | Measured per stage and per step; the report shows the trade-off. |
| LiteLLM cannot forward OpenRouter multimodal embeddings | those calls are missing from the LiteLLM UI | `IMG_EMBED_DIRECT=1` calls OpenRouter directly; rag-api records tokens and time itself. Verified not needed on 2026-12-21. |

### Known issues (v0.4)

Found in the final review and left for a later version; none changes the reported results beyond what is noted.

- **Rerank fallback count is a lower bound.** Only replies with no readable JSON ranking are counted; a reply like `{"ranking": []}` or with non-numeric entries keeps the previous order without being counted, and `true` is read as candidate 1.
- **Nested JSON in a rerank reply** (`{"ranking": [...], "why": {...}}`) is not parsed and falls back to the previous order (counted).
- **Page references come first among the candidates.** The page-reference stage can lower Hit@1 before rerank, and when a rerank reply cannot be parsed the referenced page keeps the lead, so in that case the rule, not the reranker, decides it.
- **Overview highlight wording**: "Rerank helped X most" would be shown even if no method gained (all gains are positive in this run).
- **Stage statistics drop a stage for a method** if a single (non-errored) result lacks that stage, for example after a crash between stages.
- **An empty candidate list would still trigger a rerank call** (not reachable in the current pipelines).
- **Printed page numbers** are read from the first line's last token and the last line's first and last tokens; a layout that prints the number elsewhere is missed.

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

Evaluation cases appear in the History tagged `eval`; the report appears in the app under "Report".

**Showcase (GitHub Pages)**:

```bash
docker compose run --rm --no-deps rag-api python -m eval.figures         # -> docs/figures/*.svg (diagrams; model names from env)
docker compose run --rm rag-api python -m eval.question_vectors          # embedding map only; paid, skips questions already done
docker compose run --rm --no-deps rag-api python -m eval.embedding_map   # -> data/eval/embedding_map.json (free)
docker compose run --rm --no-deps rag-api python -m eval.showcase        # -> docs/index.html (single file, ~11 MB)
docker compose run --rm --no-deps rag-api python -m eval.embedding_map --check
docker compose run --rm --no-deps rag-api python -m eval.showcase --check
```

Commit `docs/index.html`, then on GitHub: Settings → Pages → Deploy from a branch → `main`, folder `/docs`.

**Viewing the HTML files**: `docs/index.html`, `report.html` and `report.zh-TW.html` are self-contained; open them directly in a browser, no server needed. From WSL: `explorer.exe docs/index.html`, or open `\\wsl$\<distro>\<path>\docs\index.html` in Windows.

**Hermes (bonus)**: `hermes mcp add` with URL `http://localhost:8001/mcp`. The MCP `ingest` / `ask` tools only read files under `data/uploads/` (or http(s) URLs), so copy PDFs there first.

`data/` is written by the container as root; clear it with `docker compose run --rm --no-deps rag-api rm -rf data/cases data/rag.db`.

---

## Demo script

About 3 minutes. Run `docker compose up -d` beforehand and check that the smoke test passes.

1. **Text question (~1 min)**: "+ New chat" → drop the PixelRAG paper PDF on the right sidebar (watch rendering → text → indexing progress, then size, pages and time) → ask "Where is the PixelRAG architecture diagram? Describe its flow." The three columns stream steps and timings; compare the page thumbnails each found, and enlarge one.
2. **Page reference (~30 s)**: ask "解析第一頁". Vectors carry no page numbers, so retrieval alone misses page 1; the page-reference rule adds it (`page ref` mark) and rerank puts it first in all three columns.
3. **Search by image (~1 min)**: same session, no text, attach a screenshot of the architecture diagram and send. Text RAG first has to `caption` the image into words; image RAG searches with the image itself; the answer starts with the page number.
4. **Text + image (~40 s)**: attach the same image and ask "Which model does the embedding step in this figure use?"; compare each column's `rerank` time.
5. **Wrap-up (~20 s)**: open the "multi-rag-lab" overview page (diagrams, highlights, worked examples; click "Open this case" on one to show ground truth and ranks), flip the ◐ theme toggle, then the Report page; finally the LiteLLM UI filtered by tag `method:image` for tokens and latency.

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

### Choosing models

The four models are LiteLLM model strings, set in `.env` (all optional; these are the defaults):

| Variable | Default | Used for |
|---|---|---|
| `GEN_MODEL` | `openai/Qwen4-35B-A3B` | generation in all three methods, image captions (must read images) |
| `JUDGE_MODEL` | `openai/gpt-oss-120b` | answer extraction in the evaluation |
| `TEXT_EMBED_MODEL` | `openai/bge-m3` | text embedding |
| `IMG_EMBED_MODEL` | `openrouter/mongodb/voyage-multimodal-3.5` | image and text+image embedding |

`openai/<name>` is a model served at `LLM_API_BASE`; `openrouter/<vendor>/<name>` is a model on OpenRouter. The app, the report, the overview page and the methods diagram show the name without that prefix. After a change, restart and rebuild what depends on it:

```bash
docker compose up -d --force-recreate litellm rag-api mcp
docker compose run --rm rag-api python -m rag_api.smoke     # every model still answers
```

Changing an embedding model makes existing indices stale: re-upload the files (or delete and recreate the session). Re-run the evaluation and `python -m eval.figures` before comparing results.

## Data sources and licences

- Evaluation data: **MMLongBench-Doc** (Ma et al., NeurIPS 2024 Datasets and Benchmarks), CC BY-NC 4.0, research use only. This repo does not include its PDFs; a script downloads them.
- Answer scoring ported from MMLongBench-Doc `eval/eval_score.py` (Apache-2.0).
- Image RAG reference: **PixelRAG** (StarTrail-org/PixelRAG), Apache-2.0.
- The original requirements (in Chinese) are in the appendix of [design.zh-TW.md](design.zh-TW.md).
