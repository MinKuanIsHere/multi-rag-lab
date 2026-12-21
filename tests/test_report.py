import re

from eval.report import build_report


def _row(round_, id_, input_type, method, ranked, score=None, total_ms=1000):
    return {"round": round_, "id": id_, "input_type": input_type, "method": method, "ranked_page_nos": ranked,
            "answer": "a", "score": score, "tokens_in": 100, "tokens_out": 10, "llm_calls": 2,
            "step_ms": {"retrieve": 30, "generate": 900}, "total_ms": total_ms, "case_id": 1, "turn_id": 1,
            "error": None}


def test_report_tables():
    gold = {"g01": {"id": "g01", "input_type": "text", "gold_pages": [2], "question": "q1", "doc_id": "d.pdf"},
            "g02": {"id": "g02", "input_type": "image", "gold_pages": [5], "question": None, "doc_id": "d.pdf"}}
    results = []
    for m, (r1, r2) in {"text": ([2, 1], [1, 5]), "image": ([1, 2], [5, 1]), "mix": ([2, 1], [5, 1])}.items():
        results += [_row(1, "g01", "text", m, r1, score=1.0), _row(1, "g02", "image", m, r2)]
    results += [_row(2, "g01", "text", "text", [2, 1], score=0.0, total_ms=3000),
                _row(2, "g02", "image", "text", [1, 5], total_ms=3000)]

    html = build_report(results, gold, ingest_ms={"d.pdf": 5000})

    # method x input_type rows with Hit@1 from round 1: text/text 1.00, image/text 0.00, image/image 1.00
    assert re.search(r"<td>text</td><td>text</td><td>1\.00</td>", html)
    assert re.search(r"<td>image</td><td>text</td><td>0\.00</td>", html)
    assert re.search(r"<td>image</td><td>image</td><td>1\.00</td>", html)
    assert "2.0s" in html  # text method total latency = median(1000, 1000, 3000, 3000) over all rounds
    assert "case study" in html and 'lang="en"' in html
    assert not re.search(r"[\u4e00-\u9fff]", html)  # English report has no CJK text
    assert "http" not in html.split("<body>")[0]  # no external assets in <head>

    zh = build_report(results, gold, ingest_ms={"d.pdf": 5000}, lang="zh-TW")
    assert "案例研究" in zh and 'lang="zh-Hant"' in zh
    assert re.search(r"<td>image</td><td>image</td><td>1\.00</td>", zh)
