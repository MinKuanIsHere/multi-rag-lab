import re

from eval.findings import page_reference_mismatches, worked_examples
from eval.overview import build_overview
from rag_api.models import model_specs

SECTIONS = ["Highlights", "How it works", "Models", "Results", "Worked examples", "Findings and limitations",
            "How to use this page"]


def _row(id_, input_type, method, ranked, score=None, case_id=1):
    return {"round": 1, "id": id_, "input_type": input_type, "method": method, "ranked_page_nos": ranked,
            "score": score, "pred": "a", "tokens_in": {"text": 600, "image": 2300, "mix": 2800}[method],
            "tokens_out": 10, "llm_calls": 2, "total_ms": 3000, "step_ms": {}, "case_id": case_id, "turn_id": 1,
            "error": None}


def _data():
    gold = {"g01": {"id": "g01", "input_type": "text", "question": "How many people with scarf are there in Page 5?",
                    "gold_pages": [4], "answer": "2", "doc_id": "a.pdf"},
            "g02": {"id": "g02", "input_type": "text", "question": "What is on page 2?", "gold_pages": [2],
                    "answer": "x", "doc_id": "a.pdf"},
            "g05": {"id": "g05", "input_type": "image", "question": None, "gold_pages": [7], "answer": None,
                    "doc_id": "b.pdf"},
            "g08": {"id": "g08", "input_type": "text+image", "question": "What does this chart show?",
                    "gold_pages": [3], "answer": "y", "doc_id": "b.pdf"}}
    results = []
    for m, ranks in {"text": ([2, 17, 4], [2, 1], [1, 2], [1, 5]), "image": ([11, 9], [2, 1], [7, 1], [3, 1]),
                     "mix": ([2, 4], [2, 1], [7, 2], [1, 3])}.items():
        results += [_row("g01", "text", m, ranks[0], 0.0), _row("g02", "text", m, ranks[1], 1.0),
                    _row("g05", "image", m, ranks[2], case_id=2), _row("g08", "text+image", m, ranks[3], case_id=2)]
    results.append({**_row("g01", "text", "text", [4]), "round": 2})  # later rounds are ignored
    return results, gold


def _text(html):
    return re.sub(r"<[^>]+>", " ", html)


def test_sections_in_order():
    results, gold = _data()
    text = _text(build_overview(results, gold, model_specs({}), {"b.pdf": (10, 15)}))
    positions = [text.find(s) for s in SECTIONS]
    assert all(p >= 0 for p in positions), dict(zip(SECTIONS, positions))
    assert positions == sorted(positions)


def test_no_results_yet():
    html = build_overview(None, None, model_specs({}), {})
    assert "No evaluation results yet" in html
    for title in ("System architecture", "Retrieval pipeline: offline indexing and online questions"):
        assert f"<title>{title}</title>" in html
    assert "Qwen4-35B-A3B" in html and "H100 with vLLM" in html and "How to use this page" in html


def test_worked_examples_one_per_type():
    results, gold = _data()
    examples = worked_examples(results, gold)
    assert [e["input_type"] for e in examples] == ["text", "image", "text+image"]
    text_ex = examples[0]
    assert text_ex["id"] == "g01"  # no text question splits the methods on Hit@1, so the first one
    assert text_ex["methods"]["text"] == {"top": [2, 17, 4], "rank": 3, "score": 0.0}
    assert examples[1]["case_id"] == 2 and examples[1]["methods"]["text"]["rank"] is None


def test_page_reference_mismatch_once_per_question():
    results, gold = _data()
    gold["g09"] = {**gold["g01"], "id": "g09", "input_type": "text+image"}  # the paired twin of g01
    results += [{**r, "id": "g09"} for r in results if r["id"] == "g01" and r["round"] == 1]
    assert [f["id"] for f in page_reference_mismatches(results, gold)] == ["g01"]


def test_page_reference_mismatch():
    results, gold = _data()
    found = page_reference_mismatches(results, gold)
    assert found == [{"id": "g01", "mentioned": 5, "gold_pages": [4], "ranks": {"text": 3, "image": None, "mix": 2}}]


def test_results_not_matching_goldset(tmp_path):
    """A regenerated goldset next to old results must not take down the landing page."""
    import json
    import sqlite3

    from eval.overview import from_dir
    results, gold = _data()
    (tmp_path / "goldset.jsonl").write_text(json.dumps(gold["g01"]) + "\n")
    stray = [{**r, "id": "gXX"} for r in results]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stray))
    db = tmp_path / "rag.db"
    sqlite3.connect(db).executescript("CREATE TABLE pages(case_id); CREATE TABLE chunks(case_id, page_id);")
    html = from_dir(tmp_path, db, model_specs({}))
    assert "No evaluation results yet" in html and "gXX" not in html


def test_overview_tradeoff():
    from tests.test_findings import GOLD, _results
    gold = {k: {**g, "id": k, "question": "q", "answer": "1", "doc_id": g["doc_id"]} for k, g in GOLD.items()}
    html = build_overview([{"case_id": 1, **r} for r in _results()], gold, model_specs({}), {})
    assert "<title>Hit@1 vs Median input tokens</title>" in html and "Hit@1 by stage" in html
    assert "Rerank" in html  # highlight


def test_example_links_to_case():
    results, gold = _data()
    html = build_overview(results, gold, model_specs({}), {})
    assert 'href="#case=1"' in html and 'href="#case=2"' in html
    assert "Page 5" in html and "PDF page 4" in html
