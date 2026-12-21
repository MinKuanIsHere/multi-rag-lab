# UI v2 and academic report — design

Date: 2026-12-21. Status: approved by the user in conversation. Extends the v0.1 spec in [README.md](../../../README.md); where they differ, this document wins.

## Why

The v0.1 UI works but does not look like a product worth recording. The user wants an Open WebUI-like layout, a project page and an academic-style report inside the app, and per-session file details. The evaluation result (mixed RAG loses on text-less pages because of RRF) stays as an honest finding.

## Decisions

### Layout (dark, Open WebUI-like)

```
┌─ left (collapsible) ─┬──────────── centre ─────────────┬─ right (collapsible) ─┐
│ ◆ multi-rag-lab      │ project page | report | chat     │ files of this session │
│ ◆ Report             │                                  │ (chat sessions only)  │
│ [+ New chat]         │                                  │                       │
│ ▾ History            │                                  │                       │
└──────────────────────┴──────────────────────────────────┴───────────────────────┘
```

- **Left sidebar**, collapsible: two plain items "multi-rag-lab" and "Report" (not a group), then "+ New chat", then the **History** group listing every session newest first. The three evaluation cases stay in History under their current names, with a small `eval` tag. All sessions behave the same (follow-ups and uploads allowed).
- **Centre** shows the selected item:
  - *multi-rag-lab*: README.md rendered as markdown (single source of truth), with the mermaid architecture diagram rendered as a diagram.
  - *Report*: the generated English `report.html`, embedded.
  - *A History session*: the existing three columns (Text / Image / Mixed RAG) per question, plus a **timestamp** per question and **markdown-rendered** answers. The composer accepts **text and images only** (image alone = search by image).
- **Right sidebar**, collapsible, only for History sessions: the session's files with **size, page count, ingest time and live ingest progress**; upload **PDF/HTML** (button and drag-and-drop) and **add URL**. It follows the selected session.
- Removed: the top Upload / URL / Export HTML buttons and the static case export feature (acceptance criterion 12 is dropped). No image or table counting.
- New session title: the first question, or the first file name if the first action is an upload.

### Report (academic format, modelled on the user's LiteLLM guardrail report)

Order: title; byline "MinKuanIsHere · Experiment run <date> (UTC) · Personal experiment report, not peer-reviewed"; link to the zh-TW version; callout "⚠ Personal experiment"; structured abstract (Background, Objective, Methods, Results, Conclusions, Keywords); 1 Introduction (research questions table); 2 Methods (2.1 System, 2.2 Dataset, 2.3 Design and procedure, 2.4 Measures, 2.5 Experimental settings, 2.6 Software and reproducibility); 3 Results (accuracy, latency, tokens); 4 Discussion (including the RRF / text-less pages finding); 5 Limitations; 6 Conclusion; How to cite (BibTeX); References; Appendix A per-question outcomes.

- Tables: "**Table N.** Caption." above; figures: "**Figure N.** Caption." below; figures are inline SVG generated in Python (no chart library).
- Citations: numbered `[n]` linking to the reference list. Every reference is verified online before it is written (MMLongBench-Doc, PixelRAG, RRF, BGE M3-Embedding, FAISS, vLLM, ANLS, LiteLLM).
- Settings section lists: models and access, k (5 retrieved / 3 to the generator), chunk 800 / overlap 100, 200 DPI, temperature 0, thinking off, RRF k = 60, rounds, page limit, hardware.
- Models table has no developer or origin columns. Access: Qwen4-35B-A3B (generation), gpt-oss-120b (judge), bge-m3 (text embedding): "H100 with vLLM"; voyage-multimodal-3.5 (image embedding): "OpenRouter API". The provider of the H100 endpoint is never named.
- English `report.html` and Traditional Chinese `report.zh-TW.html`, same content and figures.

### Evaluation cases show ground truth and correctness

- In evaluation cases only, each question shows a **Ground truth** box: gold page(s) and the reference answer (image-only questions: gold page only).
- Each column shows its retrieval outcome ("gold at rank N ✓" or "gold not in top 5 ✗"), a green border on the gold page thumbnail, and the answer score with the judge-extracted short answer.
- Data comes from `data/eval/results.jsonl` + `goldset.jsonl`, matched by `turn_id`; no extra labelling.
- Evaluation cases show **round 1 only**; rounds 2–3 exist only for latency medians and are hidden in the UI.
- Live (user-created) sessions show none of this.

### Read-only showcase for GitHub Pages (single HTML file)

- `python -m eval.showcase` builds **one self-contained file** `docs/index.html` from the same frontend code in a static mode: README (project page), both reports, and the three evaluation cases (round 1, with ground truth), with page thumbnails and query images embedded as low-resolution data URIs. Personal live sessions are not included.
- Same layout; composer, uploads, + URL and New chat are disabled, and a banner reads "Read-only showcase — live chat runs locally (see Quick start)". Opening a case replays it with recorded timing ("Show all" skips).
- Expected size 5–8 MB (mermaid ~3 MB plus thumbnails). Thumbnails come from MMLongBench PDFs (CC BY-NC 4.0): published non-commercially with attribution shown in the showcase; the PDFs themselves are still never committed.

### Frontend libraries

Vendored into `web/vendor/` so pages work offline: marked (markdown), DOMPurify (sanitising rendered HTML), mermaid (diagram).

## Approaches considered

- Report page: **embed the generated report.html** (chosen: one artifact, also usable as a standalone file) vs re-render the report in JS (duplicate logic).
- Project page: **render README.md** (chosen: no second copy to keep in sync) vs a hand-written page.
- Charts: **server-side SVG** (chosen: works in the standalone HTML, no dependency) vs a JS chart library.

## Out of scope

Image or table detection in PDFs, per-case export buttons, live chat in the showcase, changing the RRF method.
