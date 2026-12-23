"""The "multi-rag-lab" page: purpose, highlights, diagrams, models, results, worked examples, findings, usage.

An HTML fragment built from the same data as the report; served at /overview and embedded in the showcase.
Works before any evaluation (results and goldset are optional)."""
import html
import json
from pathlib import Path
from statistics import median

from rag_api.models import ModelSpec

from . import figures
from .figures import LABELS
from .findings import (INPUT_TYPES, METHODS, STAGES, hit1, page_reference_mismatches, rerank_effect, rrf_finding,
                       stage_hit1, text_coverage, tradeoff, worked_examples)
from .report import textless_pages

TOP_N = 5  # pages retrieved per method (rag_api.config.RETRIEVE_N)


def _esc(s) -> str:
    return html.escape(str(s))


def _pages(pages: list[int]) -> str:
    return ("PDF page " if len(pages) == 1 else "PDF pages ") + ", ".join(map(str, pages))


def _rank(rank: int | None) -> str:
    return f"rank {rank}" if rank else f"not in top {TOP_N}"


def page_reference_sentence(item: dict) -> str:
    ranks = ", ".join(f"{LABELS[m]} {_rank(item['ranks'].get(m))}" for m in METHODS if m in item["ranks"])
    return (f"Question {_esc(item['id'])} refers to “Page {item['mentioned']}” but the evidence is "
            f"{_pages(item['gold_pages'])}: printed page numbers differ from PDF page order (for example on a "
            f"two-page spread). Vectors carry no page numbers, so only the page-reference rule can use it: the PDF "
            f"page and pages printed with that number join the rerank candidates. Gold page: {ranks}.")


def rrf_sentence(f: dict) -> str:
    image = f"{f['image']:.2f}" if f["image"] is not None else "n/a"
    return (f"Mixed RAG did not combine the strengths of both rankings: on {_esc(f['input_type'])} questions its "
            f"Hit@1 was {f['mix']:.2f} against {image} for Image RAG. In {_esc(f['doc'])}, {f['n']} of {f['total']} "
            f"pages have no text layer, so they never appear in the text ranking; under reciprocal rank fusion a page "
            f"found only by the image ranking gets one term, and pages found by both rankings outrank it.")


def _figure(svg: str, caption: str) -> str:
    return f'<figure class="card">{svg}<figcaption>{_esc(caption)}</figcaption></figure>'


def _example(e: dict) -> str:
    question = f"“{_esc(e['question'])}”" if e["question"] else "(image-only question: the query is an image)"
    head = "".join(f"<th>{LABELS[m]}</th>" for m in METHODS if m in e["methods"])
    tops, outcomes = [], []
    for m in METHODS:
        if m not in e["methods"]:
            continue
        r = e["methods"][m]
        tops.append(", ".join(f"<b>{p}</b>" if p in e["gold_pages"] else str(p) for p in r["top"]) or "—")
        score = f" · answer score {r['score']:.2f}" if r["score"] is not None else ""
        outcomes.append(_esc(("hit at rank 1" if r["rank"] == 1 else "gold " + _rank(r["rank"])) + score))
    ref = f" · reference answer: {_esc(e['reference'])}" if e["reference"] else ""
    return (f'<div class="example"><h3>{_esc(e["id"])} · {_esc(e["input_type"])} question</h3>'
            f'<p>{question}</p><p class="muted">Gold: {_pages(e["gold_pages"])}{ref}</p>'
            f'<table><tr><th></th>{head}</tr><tr><td>Top 3 pages (gold in bold)</td>'
            f'{"".join(f"<td>{t}</td>" for t in tops)}</tr><tr><td>Outcome</td>'
            f'{"".join(f"<td>{o}</td>" for o in outcomes)}</tr></table>'
            f'<p><a href="#case={int(e["case_id"])}">Open this case →</a></p></div>')


def build_overview(results: list[dict] | None, gold: dict | None, models: list[ModelSpec],
                   textless: dict[str, tuple[int, int]]) -> str:
    results = [r for r in results or [] if gold and r["id"] in gold]  # stale rows from an older goldset
    have = any(r["round"] == 1 for r in results)
    acc = hit1(results, gold) if have else {}
    first = [r for r in results or [] if r["round"] == 1]
    runs = [r for r in results if not r.get("error")]  # cost counts only questions a method ran
    tokens = {m: median(r["tokens_in"] for r in runs if r["method"] == m)
              for m in METHODS if have and any(r["method"] == m for r in runs)}
    stages = stage_hit1(results, gold) if have else {}
    rrf = rrf_finding(results, gold, textless) if have and not stages else None  # v3 data only; v4 measures fusion
    refs = page_reference_mismatches(results, gold) if have else []

    if have:
        overall = {m: acc[(m, "all")] for m in METHODS if (m, "all") in acc}
        top = max(overall.values())
        best = " and ".join(LABELS[m] for m in overall if overall[m] == top)
        cheap = min(tokens, key=tokens.get)
        n_q = len({r["id"] for r in first})
        highlights = [f"Best overall Hit@1 on {n_q} evaluation questions: <b>{best}</b> ({top:.2f}).",
                      f"Cheapest per question: <b>{LABELS[cheap]}</b>, {tokens[cheap]:.0f} input tokens (median)."]
        if rrf:
            highlights.append(_esc(f"Mixed RAG fell behind on {rrf['input_type']} questions: {rrf['n']} of "
                                   f"{rrf['total']} pages in {rrf['doc']} have no text layer."))
        gains = {m: b - a for m, (a, b) in rerank_effect(results, gold).items()}
        if gains:
            m = max(gains, key=gains.get)
            a, b = rerank_effect(results, gold)[m]
            highlights.append(f"Rerank helped <b>{LABELS[m]}</b> most: Hit@1 {a:.2f} → {b:.2f}.")
    else:
        highlights = ["Results appear here after an evaluation run."]
    highlights.append("Every step is shown with its time and token count, streamed live when run locally (the online demo replays "
                      "recorded runs); all model calls go through LiteLLM.")

    model_rows = "".join(f"<tr><td>{_esc(s.display)}</td><td>{_esc(s.role)}</td><td>{_esc(s.access)}</td></tr>"
                         for s in models)
    if have:
        types = [x for x in INPUT_TYPES if any((m, x) in acc for m in METHODS)]
        hit_chart = figures.bar_chart(types, {m: [acc.get((m, x)) for x in types] for m in METHODS},
                                      y_label="Hit@1", y_max=1.0)
        tok_chart = figures.bar_chart(["tokens in"], {m: [tokens.get(m)] for m in METHODS},
                                      y_label="Median input tokens", fmt="{:.0f}")
        results_html = _figure(hit_chart, "Hit@1 by input type (round 1).")
        if stages:
            trade = tradeoff(results, gold)
            names = [s for s in STAGES if any(s in v for v in stages.values())]
            results_html += (
                _figure(figures.scatter_panels(
                    {x: {m: (v["hit1"], v["tokens"]) for m, v in ms.items()} for x, ms in trade.items()},
                    x_label="Median input tokens", y_label="Hit@1",
                    x_ranges={x: {m: (v["tokens_q1"], v["tokens_q3"]) for m, v in ms.items()} for x, ms in trade.items()}),
                        "Trade-off: accuracy against cost, by input type (up and left is better); the line spans "
                        "the middle half of questions.") +
                _figure(figures.line_chart([s.replace("_", " ") for s in names],
                                           {m: [v.get(s) for s in names] for m, v in stages.items()},
                                           x_label="stage", y_label="Hit@1"),
                        "Hit@1 by stage: retrieval, page references, rerank (mixed RAG also before the fusion fix)."))
        results_html += (_figure(tok_chart, "Median input tokens per question.") +
                        '<p>Full tables, latency and method details: open <a href="#report">Report</a>.</p>')
        examples = "".join(_example(e) for e in worked_examples(results, gold))
    else:
        results_html = ('<p class="muted">No evaluation results yet. Run <code>python -m eval.goldset</code>, then '
                        '<code>python -m eval.run_eval</code> and <code>python -m eval.report</code>.</p>')
        examples = '<p class="muted">No evaluation results yet.</p>'

    findings = []
    if rrf:
        findings.append(rrf_sentence(rrf))
    coverage = text_coverage(results, gold) if have else None
    if coverage:
        findings.append(_esc(f"{len(coverage['docs'])} documents have no text layer, so text RAG found nothing for "
                             f"their {coverage['questions']} questions; on the other documents Hit@1 was ") +
                        ", ".join(f"{LABELS[m]} {v:.2f}" for m, v in coverage["hit1_on_text_docs"].items()) + ".")
    if "retrieve_plain" in stages.get("mix", {}):
        findings.append(f"Fusion fix: mixed RAG's Hit@1 after retrieval was {stages['mix']['retrieve_plain']:.2f} "
                        f"with plain RRF and {stages['mix']['retrieve']:.2f} when pages without a text layer keep "
                        f"their image rank.")
    findings += [page_reference_sentence(item) for item in refs] or [
        "Vectors carry no page numbers; pages a question names (“page 5”) join the rerank candidates by rule, and "
        "page metadata (file, page number) is shown with every hit."]
    if have:
        docs = len({gold[r["id"]]["doc_id"] for r in first})
        findings.append(f"The evaluation has {len({r['id'] for r in first})} questions from {docs} documents; small "
                        f"differences are not statistically significant. The reranker is the generator model itself.")

    return f"""<div class="overview">
<h1>multi-rag-lab</h1>
<p class="lead">Upload a PDF, an HTML page or a URL, ask with text, an image or both, and compare three retrieval
methods side by side: <b>Text RAG</b>, <b>Image RAG</b> and <b>Mixed RAG</b>.<br>
Each method retrieves pages on its own and answers with the same generator, prompt and k.<br>
A small evaluation on MMLongBench-Doc measures which method suits which kind of question, and at what cost.</p>
<h2>Highlights</h2><ul>{"".join(f"<li>{h}</li>" for h in highlights)}</ul>
<h2>How it works</h2>
{_figure(figures.pipeline_svg(models), "Pipeline: offline indexing, then each method searches its own index for every question.")}
{_figure(figures.system_svg(models), "System: tools in rag-api and the models behind the LiteLLM proxy.")}
<h2>Models</h2><table><tr><th>Model</th><th>Role</th><th>Access</th></tr>{model_rows}</table>
<h2>Results</h2>{results_html}
<h2>Worked examples</h2><p>One evaluation question per input type: the pages each method put first.</p>{examples}
<h2>Findings and limitations</h2><ul>{"".join(f"<li>{f}</li>" for f in findings)}</ul>
<h2>How to use this page</h2>
<p><b>Running locally:</b> click <b>New chat</b>, drop a PDF or HTML file (or paste a URL) in the right panel, wait
until it is ready, then ask with text, an image or both. The three methods answer side by side with their pages,
steps, time and tokens. <b>Report</b> opens the full evaluation report; <b>History</b> lists past sessions.</p>
<p><b>Showcase (read-only):</b> open an <b>eval</b> case under History to replay its questions with the ground truth
and each method's outcome; the answers replay with their recorded timing, and <b>Show all</b> skips the replay.
Uploading and asking are switched off.</p>
</div>"""


def from_dir(eval_dir: Path, db_path: Path, models: list[ModelSpec]) -> str:
    results_path, gold_path = eval_dir / "results.jsonl", eval_dir / "goldset.jsonl"
    if not (results_path.exists() and gold_path.exists()):
        return build_overview(None, None, models, {})
    gold = {g["id"]: g for g in map(json.loads, gold_path.read_text().splitlines())}
    results = [r for r in map(json.loads, results_path.read_text().splitlines()) if r["id"] in gold]
    return build_overview(results, gold, models, textless_pages(db_path, results, gold))
