"""Facts computed from round-1 results, shared by the report and the overview page."""
import re
from statistics import mean, median, quantiles

METHODS = ("text", "image", "mix")
INPUT_TYPES = ("text", "image", "text+image")
PAGE_REF = re.compile(r"\bpage\s+(\d+)", re.I)


def gold_rank(ranked: list[int], gold_pages: list[int]) -> int | None:
    return next((i for i, p in enumerate(ranked, 1) if p in gold_pages), None)


def _first(results: list[dict], gold: dict) -> list[dict]:
    return [r for r in results if r["round"] == 1 and r["id"] in gold]


def hit1(results: list[dict], gold: dict) -> dict[tuple[str, str], float]:
    """Hit@1 per (method, input type), plus (method, "all")."""
    rows = _first(results, gold)
    out = {}
    for m in METHODS:
        for x in (*INPUT_TYPES, "all"):
            sel = [r for r in rows if r["method"] == m and (x == "all" or gold[r["id"]]["input_type"] == x)]
            if sel:
                out[(m, x)] = mean(gold_rank(r["ranked_page_nos"], gold[r["id"]]["gold_pages"]) == 1 for r in sel)
    return out


def rrf_finding(results: list[dict], gold: dict, textless: dict[str, tuple[int, int]]) -> dict | None:
    """Mixed RAG behind the better single method on some input type, explained by the document with the largest
    share of text-less pages. None when mixed RAG is never behind or no page counts are known."""
    acc = hit1(results, gold)
    behind = [x for x in INPUT_TYPES if ("mix", x) in acc and
              acc[("mix", x)] < max(acc.get(("text", x), 0), acc.get(("image", x), 0))]
    if not behind or not textless:
        return None
    doc, (n, total) = max(textless.items(), key=lambda kv: kv[1][0] / max(kv[1][1], 1))
    x = behind[-1]
    return {"doc": doc, "n": n, "total": total, "input_type": x, "mix": acc[("mix", x)],
            "image": acc.get(("image", x))}


def worked_examples(results: list[dict], gold: dict) -> list[dict]:
    """One round-1 question per input type: the first where the methods disagree on Hit@1, else the first."""
    rows = _first(results, gold)
    out = []
    for x in INPUT_TYPES:
        ids = list(dict.fromkeys(r["id"] for r in rows if gold[r["id"]]["input_type"] == x))
        if not ids:
            continue

        def methods(qid):
            g = gold[qid]["gold_pages"]
            return {r["method"]: {"top": r["ranked_page_nos"][:3], "rank": gold_rank(r["ranked_page_nos"], g),
                                  "score": r.get("score")} for r in rows if r["id"] == qid}

        split = [q for q in ids if len({m["rank"] == 1 for m in methods(q).values()}) > 1]
        qid = (split or ids)[0]
        g = gold[qid]
        case_id = next(r["case_id"] for r in rows if r["id"] == qid)
        out.append({"id": qid, "input_type": x, "question": g.get("question"), "gold_pages": g["gold_pages"],
                    "reference": g.get("answer"), "case_id": case_id, "methods": methods(qid)})
    return out


def page_reference_mismatches(results: list[dict], gold: dict) -> list[dict]:
    """Questions that say "page N" where N is not a gold PDF page (printed page labels differ from PDF order)."""
    rows = _first(results, gold)
    out, seen = [], set()
    for qid, g in gold.items():
        match = PAGE_REF.search(g.get("question") or "")
        if not match or int(match.group(1)) in g["gold_pages"] or g["question"] in seen:  # one per paired question
            continue
        seen.add(g["question"])
        ranks = {r["method"]: gold_rank(r["ranked_page_nos"], g["gold_pages"]) for r in rows if r["id"] == qid}
        out.append({"id": qid, "mentioned": int(match.group(1)), "gold_pages": g["gold_pages"], "ranks": ranks})
    return out


# --- v4: stages, trade-offs, documents, pairs -------------------------------------------------------------------
STEPS = ("caption", "embed_query", "retrieve", "rerank", "generate")
STAGES = ("retrieve_plain", "retrieve", "page_ref", "rerank")


def _hit(r: dict, gold: dict, ranking: list[int] | None = None, k: int = 1) -> bool:
    rank = gold_rank(r["ranked_page_nos"] if ranking is None else ranking, gold[r["id"]]["gold_pages"])
    return rank is not None and rank <= k


def _by_method(rows: list[dict]) -> dict[str, list[dict]]:
    return {m: [r for r in rows if r["method"] == m] for m in METHODS if any(r["method"] == m for r in rows)}


def stage_hit1(results: list[dict], gold: dict) -> dict[str, dict[str, float]]:
    """Hit@1 after each retrieval stage, per method; {} for results recorded before v4 (no stages)."""
    out = {}
    for m, rows in _by_method([r for r in _first(results, gold) if r.get("stage_rankings")]).items():
        out[m] = {s: mean(_hit(r, gold, r["stage_rankings"][s]) for r in rows)
                  for s in STAGES if all(s in r["stage_rankings"] for r in rows)}
    return out


def hit_curve(results: list[dict], gold: dict) -> dict[str, list[float]]:
    return {m: [mean(_hit(r, gold, k=k) for r in rows) for k in range(1, 6)]
            for m, rows in _by_method(_first(results, gold)).items()}


def _runs(results: list[dict], gold: dict) -> list[dict]:
    """Rows where the method actually ran (all rounds). Cost statistics use these only: a method that stopped at once
    (e.g. text RAG on a PDF without a text layer) spent nothing, which would drag its medians down."""
    return [r for r in results if r["id"] in gold and not r.get("error")]


def _iqr(values: list[float]) -> tuple[float, float]:
    return tuple(quantiles(values, n=4)[::2]) if len(values) > 1 else (values[0], values[0])


def distributions(results: list[dict], gold: dict, key: str) -> dict[str, dict[str, list[float]]]:
    """Every run's value of `key` (e.g. total_ms, tokens_in), per input type and method."""
    runs = _runs(results, gold)
    return {x: {m: [r[key] for r in rows] for m, rows in
                _by_method([r for r in runs if gold[r["id"]]["input_type"] == x]).items()}
            for x in INPUT_TYPES if any(gold[r["id"]]["input_type"] == x for r in runs)}


def step_distributions(results: list[dict], gold: dict) -> dict[str, dict[str, list[float]]]:
    """Every run's time per step (ms), per step and method."""
    by_method = _by_method(_runs(results, gold))
    return {s: {m: [r["step_ms"][s] for r in rows if s in r["step_ms"]] for m, rows in by_method.items()}
            for s in STEPS if any(s in r["step_ms"] for rows in by_method.values() for r in rows)}


def score_distributions(results: list[dict], gold: dict) -> dict[str, dict[str, list[float]]]:
    """Round-1 answer scores per input type and method; a method that could not run scores 0."""
    rows = [r for r in _first(results, gold) if r.get("score") is not None or r.get("error")]
    return {x: {m: [r["score"] or 0.0 for r in sel] for m, sel in
                _by_method([r for r in rows if gold[r["id"]]["input_type"] == x]).items()}
            for x in INPUT_TYPES if any(gold[r["id"]]["input_type"] == x for r in rows)}


def tradeoff(results: list[dict], gold: dict) -> dict[str, dict[str, dict[str, float]]]:
    """Per input type and method: Hit@1 (round 1, every question) and the median and quartiles of input tokens and
    time per question (all rounds, runs only)."""
    runs = _runs(results, gold)
    out = {}
    for x in INPUT_TYPES:
        first = _by_method([r for r in _first(results, gold) if gold[r["id"]]["input_type"] == x])
        every = _by_method([r for r in runs if gold[r["id"]]["input_type"] == x])
        for m, rows in first.items():
            if m not in every:
                continue
            tokens, ms = [r["tokens_in"] for r in every[m]], [r["total_ms"] for r in every[m]]
            (tq1, tq3), (mq1, mq3) = _iqr(tokens), _iqr(ms)
            out.setdefault(x, {})[m] = {"hit1": mean(_hit(r, gold) for r in rows), "tokens": median(tokens),
                                        "ms": median(ms), "tokens_q1": tq1, "tokens_q3": tq3, "ms_q1": mq1,
                                        "ms_q3": mq3}
    return out


def step_medians(results: list[dict], gold: dict) -> dict[str, dict[str, float]]:
    """Median ms per step and method, runs only."""
    steps = step_distributions(results, gold)
    return {m: {s: median(steps[s][m]) for s in steps if steps[s].get(m)} for m in METHODS
            if any(steps[s].get(m) for s in steps)}


CONTEXT_K = 3  # pages the generator sees (rag_api.config.CONTEXT_K)
OFFLINE_PARTS = {"rendering": "render_ms", "text extraction": "text_ms", "text index": "text_index_ms",
                 "image index": "image_index_ms"}
OFFLINE_NEEDS = {"text": ("text extraction", "text index"), "image": ("rendering", "image index"),
                 "mix": ("rendering", "text extraction", "text index", "image index")}
CHAT_STEPS = ("caption", "rerank", "generate")


def answer_by_retrieval(results: list[dict], gold: dict) -> dict[str, dict[str, tuple[float | None, int]]]:
    """Round-1 answer score when the gold page reached the generator (in the top CONTEXT_K) and when it did not:
    {method: {"in": (mean, n), "out": (mean, n)}}; a method that could not run scores 0 and counts as "out"."""
    rows = [r for r in _first(results, gold) if r.get("score") is not None or r.get("error")]
    out = {}
    for m, sel in _by_method(rows).items():
        split = {"in": [], "out": []}
        for r in sel:
            reached = bool(set(r["ranked_page_nos"][:CONTEXT_K]) & set(gold[r["id"]]["gold_pages"]))
            split["in" if reached else "out"].append(r["score"] or 0.0)
        out[m] = {k: (mean(v) if v else None, len(v)) for k, v in split.items()}
    return out


def call_split(results: list[dict], gold: dict) -> dict[str, tuple[float, float]]:
    """Median chat (LLM) and embedding calls per question, runs only. Chat calls are the caption, rerank and answer
    steps that ran; the rest of the recorded model calls are embeddings."""
    out = {}
    for m, rows in _by_method(_runs(results, gold)).items():
        chat = [sum(s in r["step_ms"] for s in CHAT_STEPS) for r in rows]
        out[m] = (median(chat), median(r["llm_calls"] - c for r, c in zip(rows, chat)))
    return out


def offline_per_page(ingest: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Median offline seconds per page for each ingest part a method needs (documents with recorded steps only)."""
    docs = [v for v in ingest.values() if isinstance(v, dict) and v.get("steps") and v.get("pages")]
    if not docs:
        return {}
    # the text index only counts documents that have one: on a PDF without a text layer it costs 0 but is useless
    with_text = [d for d in docs if d["steps"].get("text_index_calls", 1)] or docs
    per_page = {part: median(d["steps"][key] / d["pages"] / 1000 for d in (with_text if part == "text index" else docs))
                for part, key in OFFLINE_PARTS.items()}
    return {m: {part: per_page[part] for part in parts} for m, parts in OFFLINE_NEEDS.items()}


def paired_outcomes(results: list[dict], gold: dict) -> dict[str, tuple[int, int, int]]:
    """Per method: question pairs whose answer score got better, stayed the same, got worse with the image."""
    return {m: (sum(b > a for a, b in ps), sum(b == a for a, b in ps), sum(b < a for a, b in ps))
            for m, ps in paired_scores(results, gold).items()}


def paired_scores(results: list[dict], gold: dict) -> dict[str, list[tuple[float, float]]]:
    """Per method, one (text, text+image) answer-score pair per paired question (round 1; a non-run scores 0)."""
    rows = [r for r in _first(results, gold) if gold[r["id"]].get("pair")]
    out = {}
    for m, sel in _by_method(rows).items():
        by_pair: dict[str, dict[str, float]] = {}
        for r in sel:
            by_pair.setdefault(gold[r["id"]]["pair"], {})[gold[r["id"]]["input_type"]] = r.get("score") or 0.0
        out[m] = [(v["text"], v["text+image"]) for _, v in sorted(by_pair.items()) if len(v) == 2]
    return out


def per_doc_hit1(results: list[dict], gold: dict) -> dict[str, dict[str, float]]:
    rows = _first(results, gold)
    docs = list(dict.fromkeys(gold[r["id"]]["doc_id"] for r in rows))
    return {d: {m: mean(_hit(r, gold) for r in sel) for m, sel in
                _by_method([r for r in rows if gold[r["id"]]["doc_id"] == d]).items()} for d in docs}


def rank_buckets(results: list[dict], gold: dict) -> dict[str, tuple[int, int, int]]:
    """Per method: questions with the gold page at rank 1, at ranks 2-5, and not in the top 5."""
    out = {}
    for m, rows in _by_method(_first(results, gold)).items():
        ranks = [gold_rank(r["ranked_page_nos"][:5], gold[r["id"]]["gold_pages"]) for r in rows]
        out[m] = (ranks.count(1), sum(1 for x in ranks if x and x > 1), ranks.count(None))
    return out


def paired(results: list[dict], gold: dict) -> dict[str, dict[str, tuple[float, float]]]:
    """Per method, over the text / text+image pairs: (text, text+image) for Hit@1 and answer score."""
    out = {}
    for m, rows in _by_method([r for r in _first(results, gold) if gold[r["id"]].get("pair")]).items():
        side = lambda x: [r for r in rows if gold[r["id"]]["input_type"] == x]  # noqa: E731
        text, both = side("text"), side("text+image")
        if text and both:
            score = lambda sel: mean(r["score"] or 0.0 for r in sel)  # noqa: E731
            out[m] = {"hit1": (mean(_hit(r, gold) for r in text), mean(_hit(r, gold) for r in both)),
                      "score": (score(text), score(both))}
    return out


def rerank_effect(results: list[dict], gold: dict) -> dict[str, tuple[float, float]]:
    return {m: (s["page_ref"], s["rerank"]) for m, s in stage_hit1(results, gold).items()
            if "page_ref" in s and "rerank" in s}


def page_ref_questions(results: list[dict], gold: dict) -> dict:
    """Only the questions that named a page: how often the referenced pages held the gold page, and Hit@1 per stage."""
    rows = [r for r in _first(results, gold) if r.get("page_refs") and r.get("stage_rankings") and not r.get("error")]
    gold_in = {r["id"] for r in rows if set(r["page_refs"]) & set(gold[r["id"]]["gold_pages"])}
    by_method = _by_method(rows)
    return {"questions": len({r["id"] for r in rows}), "gold_in_refs": len(gold_in),
            "n": {m: len(sel) for m, sel in by_method.items()},
            "by_stage": {m: {s: mean(_hit(r, gold, r["stage_rankings"][s]) for r in sel)
                             for s in ("retrieve", "page_ref", "rerank")} for m, sel in by_method.items()}}


def text_coverage(results: list[dict], gold: dict) -> dict | None:
    """Documents where text RAG found no text layer at all, and Hit@1 of every method on the other documents."""
    rows = _first(results, gold)
    text_rows = lambda d: [r for r in rows if r["method"] == "text" and gold[r["id"]]["doc_id"] == d]  # noqa: E731
    docs = [d for d in dict.fromkeys(gold[r["id"]]["doc_id"] for r in rows)
            if text_rows(d) and all(r.get("error") for r in text_rows(d))]
    if not docs:
        return None
    rest = [r for r in rows if gold[r["id"]]["doc_id"] not in docs]
    return {"docs": docs, "questions": len({r["id"] for r in rows if gold[r["id"]]["doc_id"] in docs}),
            "hit1_on_text_docs": {m: mean(_hit(r, gold) for r in sel) for m, sel in _by_method(rest).items()}}


def page_ref_effect(results: list[dict], gold: dict) -> tuple[dict[str, tuple[float, float]], int]:
    """Hit@1 before and after page references, per method, and how many questions named a page."""
    stages = stage_hit1(results, gold)
    per_method = {m: (s["retrieve"], s["page_ref"]) for m, s in stages.items() if "retrieve" in s and "page_ref" in s}
    questions = len({r["id"] for r in _first(results, gold) if r.get("page_refs")})
    return per_method, questions
