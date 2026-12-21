# v4: rerank for every method, page references, better fusion, 100-question evaluation — design

Date: 2026-12-22. Status: draft for the user's review. Extends the v3 design
([2026-12-22-v3-models-diagrams-overview-design.md](2026-12-22-v3-models-diagrams-overview-design.md)); where they
differ, this document wins.

## Why

The v3 evaluation answered "which method suits which input type" on 10 questions, 8 of them from one PDF. It also
surfaced three concrete retrieval failures: a question that names a page ("Page 5", or the user's own test
"解析第一頁") is not helped by that page number; mixed RAG's plain RRF buries pages that have no text layer; and no
method gets a second look at its candidates. The user wants (1) the retrieval problems fixed, with every method
keeping its identity (text RAG, image RAG, mixed RAG) and each gaining a rerank stage, (2) a larger, more credible
evaluation, and (3) a report that shows trade-offs and states specific, data-backed findings.

## Goals

1. **Rerank in all three methods**, done by the same model for all of them: the generator `GEN_MODEL`
   (Qwen4-35B-A3B), listwise, one call per method per question.
2. **Page references** (all three methods): a question that names a page puts that page into the candidates.
3. **Better fusion** in mixed RAG: a page with no text layer is not penalised for missing from the text ranking.
4. **Evaluation of 100 questions**: 10 PDFs × 10 questions, one case per PDF, paired text / text+image design,
   image-only questions with a reference answer.
5. **Stage-wise measurement for free**: every run records the ranking after each stage, so the report shows what
   each stage adds without extra runs.
6. **Report and overview with trade-off charts** and more analysis charts; findings computed from the data.
7. **Naming**: evaluation cases `case_NN_<doc-slug>`; every question shows its input type.

## Non-goals

- Filling text-less pages with VLM-written text at ingest ("B"). That would make text RAG see image content; it can
  be a fourth method later.
- Other rerankers (the LLM API's `BGE-Reranker-V2-M3` text cross-encoder is noted in the report as an alternative
  for text RAG, not run).
- Page references for HTML/URL uploads (their tiles have no page numbers).
- Changing PixelRAG's rendering or the embedding models.

## Anti-goals (a failure even if it works)

- A method's rerank sees evidence of another modality (text RAG's reranker sees an image, or image RAG's sees page
  text).
- The three methods differ in anything but the modality they retrieve and rerank with: same reranker model, same
  candidate count, same prompt template, same k, temperature 0.
- The evaluation path differs from what the UI runs.
- The page-reference rule decides the answer by itself: referenced pages only join the candidates; rerank still
  decides their position.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| Rerank with a model per modality (BGE cross-encoder for text, VLM for images) | Each method gets its best tool; method differences then partly come from different rerankers | Rejected |
| **Same VLM reranks all three, each with its own evidence** | Fair comparison; text RAG's rerank is slower and costlier than a cross-encoder | **Chosen by the user** |
| LangChain retrievers (EnsembleRetriever, compressors) | Orchestration only; its ensemble is RRF with the same text-less-page problem, no page references, and it blurs per-step timing | Rejected |
| Pointwise rerank (one call per candidate) | Simple scores; 10 calls per method per question | Rejected for listwise (one call) |
| Questions: all distinct | Only 7 MMLongBench documents qualify before any page limit | Rejected |
| **Questions: paired design** (text+image = a visual text question + its evidence image) | Text+image questions are not new questions; gains a clean "does the image help?" comparison; 51 documents qualify | **Chosen by the user** |

## Retrieval pipeline (each method)

```
query ─▶ [caption]* ─▶ embed ─▶ retrieve top 10 (RERANK_N)
                                   │  ranking "retrieve" (mix: fused, see Fusion)
                                   ▼
                          page references prepended (dedup)
                                   │  ranking "page_ref"
                                   ▼
                          rerank by GEN_MODEL (listwise)
                                   │  ranking "rerank"  → top 5 for metrics, top 3 to the generator
                                   ▼
                               generate
* caption only when the query has an image (text RAG and mix, as today)
```

- `RERANK_N = 10` candidates (`config`), `RETRIEVE_N = 5` ranked for metrics, `CONTEXT_K = 3` to the generator
  (both unchanged).
- New step `rerank` with its own time and tokens, LiteLLM tag `stage:rerank`.

### Rerank

- One chat call to alias `gen` (thinking off, temperature 0), listwise. The prompt gives the question (and the query
  image when there is one, for image RAG and mix only; text RAG gets the caption text, as in its retrieval), then
  the candidates numbered 1..n, and asks for a JSON object `{"ranking": [candidate numbers, most relevant first]}`.
- Evidence per method — the same evidence the method later gives the generator:
  - text RAG: each candidate page's retrieved chunk text (page text when the page came from a page reference),
    truncated to 1,500 characters per page;
  - image RAG: each candidate page image (JPEG, 768 px wide to bound tokens), labelled `[candidate i]`;
  - mixed RAG: the image plus the page text truncated to 1,000 characters.
- Candidate labels are candidate numbers, not page numbers, so the reranker cannot favour a page by its number.
- Parsing: keep valid, unique candidate numbers in the order given; append any missing candidates in their previous
  order. If the reply cannot be parsed, keep the previous order and emit a `rerank_fallback` event (counted in the
  report).

### Page references

- Recognised in the question text (case-insensitive): English `page N`, `p. N`, `pg N`, `slide N`; Chinese
  `第 N 頁` / `第N页` with Arabic or Chinese numerals (一 … 九十九).
- Each PDF page stores **printed labels** at ingest: integers that are the first or last token of one of the first
  three or last three non-empty lines of its `pdftotext -layout` text. A two-page spread has two (the brochure's PDF
  page 4 carries printed pages 4 and 5 — this is why g01's "Page 5" is PDF page 4). Stored as a JSON list on
  `pages` (`labels`), shown nowhere yet.
- For a reference N, the candidates gain: PDF page N of each PDF in the case, and every page whose labels contain N.
  They are prepended (deduplicated) to the retrieved candidates; the total stays capped at `RERANK_N` by dropping
  the lowest retrieved pages.
- HTML/URL tiles have no labels and no page numbers in this sense; references are ignored for them.

### Fusion (mixed RAG)

- Unchanged: RRF with k = 60 over the top-20 text ranking and top-20 image ranking.
- Changed: a page **with no text layer** (see Calls: fewer than 50 characters of page text) gets its text term imputed from its image rank
  (`1/(k + r_image)` counted twice). A page that has text but is not in the text ranking gets no text term, as
  before — its absence is evidence.
- Both fusions are computed in every mix run (no extra calls); the plain one is recorded as `retrieve_plain` so the
  report measures the change.

## Evaluation

### Goldset (`python -m eval.goldset`)

- 10 MMLongBench-Doc documents, at most 60 pages (the platform limit), shortest first, each with at least 4
  answerable, single-evidence-page questions of which at least 3 have Chart/Figure/Table evidence and whose evidence
  page has an extractable embedded image (current `pdfimages` filter: type `image`, ≥ 200×200, grey std ≥ 20), plus
  at least 3 further pages with an extractable image for the image-only questions.
- Per document, 10 questions with ids `dNN-qMM`:
  - **4 text**: 3 visual + 1 pure-text where available (else 4 visual).
  - **3 text+image**: the 3 visual text questions again, with their evidence page's largest image attached; same
    gold page and answer. Each pair shares a `pair` key.
  - **3 image-only**: the largest image of three other pages that have one (not the paired pages). Question text is
    empty; **reference answer = the gold PDF page number**, `answer_format: "Int"`.
- If fewer than 10 documents qualify, the run stops and says how many did (no silent relaxing).

### Image-only questions get an answer

The fixed question for an image-only query becomes: "Which page of the document shows this image? Give the page
number first, then describe briefly what the page shows." Evidence labels are `[p.N]` (PDF page numbers) for every
method, so every method can answer. Scored with the official Int rule after judge extraction.

### Runs

- `python -m eval.run_eval --rounds 3`: 100 questions × 3 methods; accuracy from round 1, latency and tokens as
  medians over rounds. Cases are created as `case_NN_<slug>` (slug: lower-case file stem, non-alphanumerics → `-`,
  at most 24 characters).
- Each result row adds `stage_rankings` (`retrieve`, `page_ref`, `rerank`; mix also `retrieve_plain`),
  `page_refs` (pages added by references), `rerank_fallback` (bool), `pair` (or null). `ranked_page_nos` stays the
  final ranking.
- Expected cost: roughly 3× today's input tokens per question (rerank sees 10 candidates); about an hour of wall
  time. The run is the user's to start.

### Measures (added)

- Hit@1/3/5 and MRR **per stage** (retrieve → page_ref → rerank; mix also retrieve_plain).
- Answer score for image-only questions (page number).
- Paired comparison: for each pair, text vs text+image Hit@1 and answer score, per method.
- Rerank fallback rate; tokens and time of the rerank step.

## Report and overview

### Figures (inline SVG, method colours, one y-axis each, light background)

1. **Trade-off: Hit@1 vs median input tokens** — one point per method, small multiples per input type.
2. **Trade-off: Hit@1 vs median time per question** — same layout.
3. **Hit@1 by stage** (retrieve → page_ref → rerank) per method; mix also shows plain RRF.
4. **Hit@k curve** (k = 1…5) per method after rerank.
5. **Tokens per correct answer** per method.
6. **Median time per step, stacked** (caption, embed, retrieve, rerank, generate) per method.
7. **Hit@1 per document × method** (heat map, sequential single hue, values printed).
8. **Gold-page rank distribution**: rank 1 / ranks 2–5 / not in top 5, per method.
9. **Paired: does the image help?** — Hit@1 and answer score, text vs text+image, per method.
10. Existing: Hit@1, MRR and answer score by input type; median input/output tokens.

Charts follow the dataviz rules already used (validated colours, legend for ≥ 2 series, `<title>` tooltips, no
dual axes). The three diagrams gain the rerank step and page references (methods) and printed labels (ingest).

### Text

- Discussion paragraphs are computed from the data: what rerank adds per method and input type; how many questions
  carried a page reference and whether the gold page then ranked first; the fusion change on text-less pages;
  paired image effect; cost of rerank. Worked examples stay one per input type.
- Limitations add: the reranker is the generator model (no independent reranker); listwise rerank is sensitive to
  prompt and candidate order; printed-label detection is a heuristic; paired text+image questions are not
  independent of their text twins.
- The overview's highlights and charts use the same helpers (figures 1, 3 and 9 there; the rest in the report).

## UI

- Steps list shows `rerank`; thumbnails show the final (reranked) top pages; a `page ref` mark on thumbnails added
  by a page reference.
- Evaluation cases: the ground-truth line per method reads e.g. "✓ gold at rank 1 (retrieval: 4)".
- Every question shows its input type tag: `text`, `image`, `text-image` (live sessions too, derived from what was
  sent).
- History lists evaluation cases as `case_NN_<slug>`.

## Data and migration

- `pages.labels` (JSON list, nullable) added by `_migrate`; existing PDF pages get labels on the next ingest only
  (the evaluation re-ingests).
- The old 10-question evaluation cases and results are replaced (the user's live sessions stay). Report, overview
  and showcase are regenerated from the new run.

## Calls made while writing this (not discussed; correct them if wrong)

- **"No text layer" means fewer than 50 characters of page text**, not "no chunks": a slide whose only text is a
  footer page number still has a chunk, and would otherwise be penalised by fusion exactly as today.
- **Text RAG retrieves enough chunks to fill 10 distinct pages** (or every page with text, if fewer), so all three
  methods rerank the same number of candidates where the document allows.
- **Showcase stays under 15 MB** (the existing test): thumbnails only for pages that appear in a turn (as today);
  if 100 questions exceed the budget, thumbnails drop to 300 px.
- **Image-only live questions** also get the new fixed question (page number, then description): the platform and
  the evaluation must run the same code.

## Left to the builder

Prompt wording, the exact numeral parser, chart geometry, how the per-stage rankings appear in events (as long as the
UI shows the final ranking and the eval line above), and test fixtures. Version line becomes v0.4.
