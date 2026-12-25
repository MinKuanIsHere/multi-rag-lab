# multi-rag-lab

[繁體中文](README.zh-TW.md) · **[Report](https://minkuanishere.github.io/multi-rag-lab/report.html)** · **[Case demo](https://minkuanishere.github.io/multi-rag-lab/)** · [Design notes](docs/design.md)

> **Personal experiment, not peer-reviewed.** Built and evaluated by one person on a small public sample; read the numbers as observations, not significant results. Inspired by [PixelRAG](https://arxiv.org/abs/2606.28344), which retrieves page screenshots instead of extracted text.

Upload a PDF, an HTML page or a URL, ask with text, an image or both, and watch **Text RAG, Image RAG and Mixed RAG** answer side by side, each step streamed with its time and tokens. A 100-question evaluation on MMLongBench-Doc then shows which method finds the right page, and at what cost.

- **Report** (academic format, English and Traditional Chinese): [online](https://minkuanishere.github.io/multi-rag-lab/report.html) · in the repo: [`docs/report.html`](docs/report.html), [`docs/report.zh-TW.html`](docs/report.zh-TW.html) (download and open in a browser).
- **Case demo** (read-only app with the 10 evaluation cases, replayed with ground truth): [online](https://minkuanishere.github.io/multi-rag-lab/) · in the repo: [`docs/index.html`](docs/index.html), one self-contained file. The online demo only replays recorded runs: uploading files, new chats, asking and live streaming need the local service (see [Quick start](#quick-start)); those controls are marked *Local only*. Each case also has an **Embedding map** tab: the PDF's stored vectors in 2D, with the questions and the pages they retrieved.

## Highlights

100 questions on 10 PDFs (4 text, 3 text + image, 3 image-only per document); Hit@1 after rerank, per input type and over all 100 questions (Overall, the figure the report uses for its summary and Fig 8); time and input tokens are medians per question over the questions each method could run (text RAG cannot run on a PDF without a text layer).

| Method | Text questions | Image-only questions | Text + image questions | Overall (100) | Time | Input tokens |
|---|---|---|---|---|---|---|
| Text RAG | 0.28 | 0.20 | 0.23 | 0.24 | 7.2 s | **3,942** |
| Image RAG | **1.00** | **0.97** | **1.00** | **0.99** | **6.9 s** | 9,870 |
| Mixed RAG | 0.95 | **0.97** | 0.97 | 0.96 | 7.8 s | 10,696 |

- **Page images beat extracted text on real documents.** 5 of the 10 PDFs are slide decks with no text layer, so text RAG cannot see them at all; even on the other 5, text RAG reaches Hit@1 0.48 against 1.00 for image RAG.
- **Rerank is the biggest single gain.** Letting the generator reorder 10 candidates lifts Hit@1 from 0.79 to 0.99 (image RAG), 0.74 to 0.96 (mixed) and 0.34 to 0.48 (text). The reranker needs the page images to tell candidates apart.
- **Questions that name a page ("Page 5", "第一頁") are now answerable.** Vectors carry no page numbers, so a rule adds the named page, by PDF number or by the number printed on the page; it found the gold page for all 12 such questions, and image and mixed RAG then ranked it first in all 12.
- **Fusing in the text ranking did not beat image RAG alone** on this set, even after fixing RRF so pages without text are not penalised (0.67 → 0.75 before rerank).
- **Accuracy costs tokens, not time.** Image and mixed RAG send about 2.5× the input tokens of text RAG (page images to the reranker and generator), yet take about the same time per question (≈ 7 s), because rerank and generation dominate for every method.

## What this project contributes

1. **A fair side-by-side platform.** All three methods share the generator, reranker, prompts and k; only the modality they retrieve and rerank with differs, and every step streams live.
2. **Stage-wise measurement in one run.** Each answer records its ranking after retrieval, page references and rerank, so the effect of each stage is measured without extra runs.
3. **Page references** with printed page numbers (including two-page spreads), and **a fusion fix** for pages without a text layer.
4. **A paired 100-question benchmark subset**: every chart question is asked with and without its evidence image, and image-only queries are scored on the page number they return.

## How it works

![Retrieval pipeline: offline, an upload becomes a text index and an image index; online, each method searches its own index for every question, then adds pages named in the question, reranks and answers](docs/figures/pipeline.svg)

**Figure 1.** Each method searches only its own index, whatever the input type: text RAG the text index (a query image is first captioned), image RAG the image index, mixed RAG both, fused with reciprocal rank fusion.

![System architecture: the tools inside rag-api, its storage, the LiteLLM proxy and the models behind it](docs/figures/system.svg)

**Figure 2.** One FastAPI service (rag-api) runs ingest, the three pipelines and per-session storage; every model call goes through LiteLLM, which records tokens and latency. Models: Qwen4-35B-A3B (captions, rerank, answers), bge-m3 (text embedding), gpt-oss-120b (evaluation judge) on H100 with vLLM, and voyage-multimodal-3.5 (image embedding) through the OpenRouter API.

## Example cases

Three questions from the [case demo](https://minkuanishere.github.io/multi-rag-lab/), one per input type. Each column is one method: its steps with their time, whether the gold page reached rank 1 (with its rank before rerank in brackets), the five pages it ranked first (gold page outlined in green), its answer, the score and its cost (input↑ / output↓ tokens, time, model calls).

![Text question on a slide deck without a text layer: text RAG stops with "no text found", image and mixed RAG rank page 1 first and answer 2](docs/figures/case-text.jpg)

**Figure 3. Text question, document without a text layer** (`case_10`, d10-q01). The slides are exported as images, so text RAG has nothing to search and stops at once. Image and mixed RAG retrieve the logo page at rank 3, rerank moves it to rank 1, and both count the two black arrows correctly.

![Text + image question: all three methods rank page 12 first, but only image and mixed RAG read route 179 from the bus in the figure](docs/figures/case-text-image.jpg)

**Figure 4. Text + image question: finding the page is not enough** (`case_06`, d06-q06). All three methods put page 12 first. Text RAG sees only the page text, which lists two services (179 and 199), so its answer is judged not answerable. Image and mixed RAG see the page image and read 179 from the bus in the figure. Image and mixed RAG used 2.4–3× the input tokens of text RAG.

![Image-only question: the query is a cropped photo; image and mixed RAG answer page 1, text RAG finds the page only at rank 5 and does not answer](docs/figures/case-image.jpg)

**Figure 5. Image-only question: "which page shows this image?"** (`case_06`, d06-q08). The query is a crop of the welcome sign on page 1, and the answer is that page number. Text RAG searches with a caption of the image and ranks page 1 only fifth, so page 1 is not among the three pages sent to the generator. Image and mixed RAG rank page 1 first and answer "Page 1".

## Quick start

Requires Docker with compose.

```bash
cp env.sample .env      # LLM_API_BASE, LLM_API_KEY, OPENROUTER_API_KEY, LITELLM_MASTER_KEY
docker compose up -d    # web app :8000 · LiteLLM UI :4000/ui · MCP :8001/mcp
docker compose run --rm rag-api python -m rag_api.smoke    # every model answers
```

Open http://localhost:8000, click **New chat**, drop a PDF in the right panel and ask. Models are set in `.env` (`GEN_MODEL`, `JUDGE_MODEL`, `TEXT_EMBED_MODEL`, `IMG_EMBED_MODEL`).

Reproduce the evaluation (downloads the MMLongBench-Doc PDFs, spends API tokens, about an hour):

```bash
docker compose run --rm --no-deps rag-api python -m eval.goldset
docker compose run --rm rag-api python -m eval.run_eval --rounds 3
docker compose run --rm --no-deps rag-api python -m eval.report      # -> docs/report.html
docker compose run --rm rag-api python -m eval.question_vectors      # optional, paid: question vectors for the Embedding map tab
docker compose run --rm --no-deps rag-api python -m eval.embedding_map   # optional, needs the line above
docker compose run --rm --no-deps rag-api python -m eval.showcase    # -> docs/index.html
```

Architecture, data model, configuration, known issues and the full design: [docs/design.md](docs/design.md).

## Cite

```bibtex
@misc{multiraglab2026,
  author       = {MinKuanIsHere},
  title        = {multi-rag-lab: Text, Image and Mixed Retrieval-Augmented Generation on Uploaded Documents --
                  A Personal Experiment},
  year         = {2026},
  howpublished = {\url{https://github.com/MinKuanIsHere/multi-rag-lab}},
  note         = {Personal experiment report, not peer-reviewed}
}
```

The image RAG method follows PixelRAG; please cite it as well:

```bibtex
@article{wang2026pixelrag,
  title   = {PixelRAG: Web Screenshots Beat Text for Retrieval-Augmented Generation},
  author  = {Wang, Y. and Li, Z. and Wang, Z. and Teiletche, P. and Jin, L. and Zaharia, M. and Gonzalez, J. E. and Min, S.},
  journal = {arXiv preprint arXiv:2606.28344},
  year    = {2026}
}
```

## Data and licences

- Code: **MIT** ([LICENSE](LICENSE)). Third-party parts keep their own licences: `eval/mmlb_score.py` (ported, Apache-2.0) and the vendored `web/vendor/` scripts (marked: MIT; DOMPurify: MPL-2.0 or Apache-2.0).
- Evaluation data: **MMLongBench-Doc** (Ma et al., NeurIPS 2024 Datasets and Benchmarks), CC BY-NC 4.0, research use only. The PDFs are downloaded by script and not included here; the case demo shows low-resolution page thumbnails with attribution.
- Answer scoring is ported from MMLongBench-Doc `eval/eval_score.py` (Apache-2.0). Page rendering uses **PixelRAG** (StarTrail-org/PixelRAG, Apache-2.0).
