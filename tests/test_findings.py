from pytest import approx

from eval import findings

GOLD = {
    "d1-q1": {"doc_id": "a.pdf", "input_type": "text", "gold_pages": [2], "pair": "d1-p1"},
    "d1-q2": {"doc_id": "a.pdf", "input_type": "text+image", "gold_pages": [2], "pair": "d1-p1"},
    "d1-q3": {"doc_id": "a.pdf", "input_type": "image", "gold_pages": [5], "pair": None},
    "d2-q1": {"doc_id": "b.pdf", "input_type": "text", "gold_pages": [3], "pair": "d2-p1"},
    "d2-q2": {"doc_id": "b.pdf", "input_type": "text+image", "gold_pages": [3], "pair": "d2-p1"},
    "d2-q3": {"doc_id": "b.pdf", "input_type": "image", "gold_pages": [7], "pair": None},
}
TEXT = {  # id: (retrieve, page_ref, rerank, score)
    "d1-q1": ([1, 2], [1, 2], [2, 1], 1.0), "d1-q2": ([1, 2], [1, 2], [1, 2], 0.0), "d1-q3": ([9], [9], [9], 0.0),
    "d2-q1": ([3], [3], [3], 1.0), "d2-q2": ([3], [3], [3], 1.0), "d2-q3": ([1, 7], [7, 1], [7, 1], 1.0),
}
COST = {"text": (100, 1000), "image": (300, 3000), "mix": (400, 4000)}


def _row(qid, method, stages, score):
    tokens, ms = COST[method]
    return {"round": 1, "id": qid, "input_type": GOLD[qid]["input_type"], "method": method,
            "pair": GOLD[qid]["pair"], "ranked_page_nos": stages["rerank"], "stage_rankings": stages,
            "page_refs": [7] if qid == "d2-q3" else [], "score": score, "tokens_in": tokens, "total_ms": ms,
            "step_ms": {"embed_query": 100, "retrieve": 10, "rerank": 200, "generate": ms - 310}}


def _results():
    rows = []
    for qid, g in GOLD.items():
        r, p, rr, score = TEXT[qid]
        gold = g["gold_pages"]
        rows.append(_row(qid, "text", {"retrieve": r, "page_ref": p, "rerank": rr}, score))
        rows.append(_row(qid, "image", {"retrieve": gold, "page_ref": gold, "rerank": gold}, 1.0))
        rows.append(_row(qid, "mix", {"retrieve_plain": [9], "retrieve": gold, "page_ref": gold, "rerank": gold}, 0.5))
    rows.append({**rows[0], "round": 2})  # later rounds count for cost only
    rows.append({**rows[0], "id": "stale"})  # not in the goldset: ignored
    return rows


def test_stage_hit1():
    s = findings.stage_hit1(_results(), GOLD)
    assert s["text"] == approx({"retrieve": 1 / 3, "page_ref": 0.5, "rerank": 2 / 3})
    assert s["image"] == approx({"retrieve": 1.0, "page_ref": 1.0, "rerank": 1.0})
    assert s["mix"] == approx({"retrieve_plain": 0.0, "retrieve": 1.0, "page_ref": 1.0, "rerank": 1.0})


def test_hit_curve_and_buckets():
    assert findings.hit_curve(_results(), GOLD)["text"] == approx([4 / 6, 5 / 6, 5 / 6, 5 / 6, 5 / 6])
    assert findings.rank_buckets(_results(), GOLD)["text"] == (4, 1, 1)


def test_cost_measures():
    assert findings.step_medians(_results(), GOLD)["text"]["rerank"] == 200
    trade = findings.tradeoff(_results(), GOLD)
    assert trade["text"]["text"] == approx({"hit1": 1.0, "tokens": 100, "ms": 1000, "tokens_q1": 100,
                                            "tokens_q3": 100, "ms_q1": 1000, "ms_q3": 1000})
    assert trade["image"]["text"]["hit1"] == 0.5


def _with_text_errors():
    """Text RAG could not run on b.pdf (no text layer): no pages, no tokens, no time."""
    return [{**r, "error": "no text found in this document", "ranked_page_nos": [], "stage_rankings": {},
             "tokens_in": 0, "total_ms": 5, "step_ms": {}, "score": None}
            if r["method"] == "text" and GOLD.get(r["id"], {}).get("doc_id") == "b.pdf" else r for r in _results()]


def test_efficiency_counts_only_runs():
    rows = _with_text_errors()
    assert findings.distributions(rows, GOLD, "tokens_in")["text"]["text"] == [100, 100]  # d1-q1 rounds 1 and 2
    assert findings.tradeoff(rows, GOLD)["text"]["text"]["tokens"] == 100  # the errored 0-token row is not a run
    assert findings.tradeoff(rows, GOLD)["text"]["text"]["hit1"] == 0.5  # accuracy still counts it as a miss


def test_score_distributions_count_errors_as_zero():
    assert findings.score_distributions(_with_text_errors(), GOLD)["text"]["text"] == [1.0, 0.0]


def test_step_distributions():
    steps = findings.step_distributions(_with_text_errors(), GOLD)
    assert steps["rerank"]["text"] == [200] * 4 and len(steps["rerank"]["image"]) == 6  # runs only, stale row out


def test_answer_by_retrieval():
    out = findings.answer_by_retrieval(_results(), GOLD)
    assert out["text"]["in"] == approx((0.8, 5)) and out["text"]["out"] == approx((0.0, 1))
    assert out["image"]["out"] == (None, 0)


def test_call_split():
    rows = [{**r, "llm_calls": 3} for r in _results()]  # rerank + generate (chat) and one query embedding
    assert findings.call_split(rows, GOLD) == {"text": (2, 1), "image": (2, 1), "mix": (2, 1)}


def test_offline_per_page():
    ingest = {"a.pdf": {"ms": 9000, "pages": 10, "steps": {"render_ms": 1000, "text_ms": 500, "text_index_ms": 2000,
                                                           "image_index_ms": 4000}},
              "b.pdf": {"ms": 50, "pages": 5}}  # no step record: ignored
    out = findings.offline_per_page(ingest)
    assert out["text"] == approx({"text extraction": 0.05, "text index": 0.2})
    slides = {"render_ms": 3000, "text_ms": 500, "text_index_ms": 0, "image_index_ms": 4000, "text_index_calls": 0}
    with_slides = findings.offline_per_page({**ingest, "c.pdf": {"ms": 1, "pages": 10, "steps": slides}})
    assert with_slides["text"]["text index"] == approx(0.2)  # a PDF with nothing to embed is not a cheap text index
    assert out["image"] == approx({"rendering": 0.1, "image index": 0.4})
    assert set(out["mix"]) == {"rendering", "text extraction", "text index", "image index"}


def test_paired_outcomes():
    assert findings.paired_outcomes(_results(), GOLD)["text"] == (0, 1, 1)  # better, same, worse


def test_paired_scores():
    assert findings.paired_scores(_results(), GOLD)["text"] == [(1.0, 0.0), (1.0, 1.0)]


def test_per_doc_and_pairs():
    per_doc = findings.per_doc_hit1(_results(), GOLD)
    assert per_doc["a.pdf"]["text"] == approx(1 / 3) and per_doc["b.pdf"]["text"] == 1.0
    assert findings.paired(_results(), GOLD)["text"] == {"hit1": approx((1.0, 0.5)), "score": approx((1.0, 0.5))}


def test_stage_effects():
    assert findings.rerank_effect(_results(), GOLD)["text"] == approx((0.5, 2 / 3))
    per_method, questions = findings.page_ref_effect(_results(), GOLD)
    assert per_method["text"] == approx((1 / 3, 0.5)) and questions == 1


def test_page_ref_questions():
    found = findings.page_ref_questions(_results(), GOLD)
    assert found["questions"] == 1 and found["gold_in_refs"] == 1
    assert found["by_stage"]["text"] == approx({"retrieve": 0.0, "page_ref": 1.0, "rerank": 1.0})
    assert found["n"] == {"text": 1, "image": 1, "mix": 1}  # per method: errored rows are not searchable


def test_text_coverage():
    rows = [{**r, "error": "no text found in this document", "ranked_page_nos": [], "stage_rankings": {}}
            if r["method"] == "text" and GOLD.get(r["id"], {}).get("doc_id") == "b.pdf" else r for r in _results()]
    cov = findings.text_coverage(rows, GOLD)
    assert cov["docs"] == ["b.pdf"] and cov["questions"] == 3
    assert cov["hit1_on_text_docs"]["text"] == approx(1 / 3) and cov["hit1_on_text_docs"]["image"] == 1.0
    assert findings.text_coverage(_results(), GOLD) is None


def test_old_results_without_stages():
    old = [{k: v for k, v in r.items() if k not in ("stage_rankings", "page_refs")} for r in _results()]
    assert findings.stage_hit1(old, GOLD) == {} and findings.rerank_effect(old, GOLD) == {}
    assert findings.page_ref_effect(old, GOLD) == ({}, 0)
