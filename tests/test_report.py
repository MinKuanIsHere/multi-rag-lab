import re

from eval.figures import bar_chart
from eval.references import REFERENCES
from eval.report import build_report
from rag_api.models import model_specs

HEADINGS = ["Abstract", "1 Introduction", "2 Methods", "3 Results", "4 Discussion", "5 Limitations",
            "6 Conclusion", "How to cite", "References", "Appendix A"]


def _row(round_, id_, input_type, method, ranked, score=None, total_ms=1000):
    return {"round": round_, "id": id_, "input_type": input_type, "method": method, "ranked_page_nos": ranked,
            "answer": "a", "pred": "a", "score": score, "tokens_in": 100, "tokens_out": 10, "llm_calls": 2,
            "step_ms": {"retrieve": 30, "generate": 900}, "total_ms": total_ms, "case_id": 1, "turn_id": 1,
            "error": None}


def _report(lang="en", models=None):
    gold = {"g01": {"id": "g01", "input_type": "text", "gold_pages": [2], "question": "q1", "doc_id": "d.pdf",
                    "answer": "42"},
            "g02": {"id": "g02", "input_type": "image", "gold_pages": [5], "question": None, "doc_id": "d.pdf",
                    "answer": None}}
    results = []
    for m, (r1, r2) in {"text": ([2, 1], [1, 5]), "image": ([1, 2], [5, 1]), "mix": ([2, 1], [5, 1])}.items():
        results += [_row(1, "g01", "text", m, r1, score=1.0), _row(1, "g02", "image", m, r2)]
    results += [_row(2, "g01", "text", "text", [2, 1], score=0.0, total_ms=3000),
                _row(2, "g02", "image", "text", [1, 5], total_ms=3000)]
    return build_report(results, gold, ingest_ms={"d.pdf": 5000}, textless={"d.pdf": (10, 15)}, lang=lang,
                        run_date="2026-12-21", models=models if models is not None else model_specs({}))


def _text(html):
    return re.sub(r"<[^>]+>", "", html)


def test_section_order():
    text = _text(_report())
    positions = [text.find(h) for h in HEADINGS]
    assert all(p >= 0 for p in positions), dict(zip(HEADINGS, positions))
    assert positions == sorted(positions)


def test_personal_experiment_disclosure():
    html = _report()
    assert "Personal experiment report, not peer-reviewed" in html
    assert "Personal experiment" in html


def test_citations_resolve():
    html = _report()
    cited = set(re.findall(r'href="#(ref-[\w-]+)"', html))
    defined = set(re.findall(r'id="(ref-[\w-]+)"', html))
    assert cited == defined == {f"ref-{r['key']}" for r in REFERENCES}


def test_figures_are_inline_svg():
    html = _report()
    assert html.count("<svg") >= 5
    assert '<img src="http' not in html and "<script" not in html


def test_models_table():
    html = _report()
    table = re.search(r"Table 3\.</b>.*?</table>", html, re.S).group(0)  # 1 RQs, 2 input types, 3 models, 4 data
    assert table.count("H100 with vLLM") == 3 and table.count("OpenRouter API") == 1
    for word in ("Alibaba", "BAAI", "MongoDB"):
        assert word not in html


def test_report_mentions_page_reference_limit():
    gold = {"g01": {"id": "g01", "input_type": "text", "gold_pages": [4], "doc_id": "d.pdf", "answer": "2",
                    "question": "How many people with scarf are there in Page 5?"}}
    results = [_row(1, "g01", "text", m, r, score=0.0) for m, r in (("text", [2, 4]), ("image", [9]), ("mix", [4]))]
    text = _text(build_report(results, gold, ingest_ms={}, run_date="2026-12-21", models=model_specs({})))
    assert "Page 5" in text and "PDF page 4" in text


MAIN_CAPTIONS = ["Retrieval (Hit@1, MRR) and answer accuracy", "Answer score when the gold page reached the generator",
                 "Offline cost per page", "Model calls per question", "Where the gains come from",
                 "Hit@1 by retrieval stage", "Accuracy against cost"]
APPENDIX_B = ["Appendix B", "Time per question", "Input tokens per question", "Hit@k for k", "Hit@1 per document",
              "Where the gold page ranked", "Does the image help"]
INGEST = {"a.pdf": {"ms": 1000, "pages": 10, "steps": {"render_ms": 1000, "text_ms": 500, "text_index_ms": 2000,
                                                       "image_index_ms": 4000}},
          "b.pdf": 2000}  # the old format (total ms only) still works


def _v4_report(lang="en", text_errors=False):
    from tests.test_findings import GOLD, _results, _with_text_errors
    gold = {k: {**g, "id": k, "question": None if g["input_type"] == "image" else f"question {k}", "answer": "1",
                "answer_format": "Int"} for k, g in GOLD.items()}
    rows = _with_text_errors() if text_errors else _results()
    results = [{"answer": "a", "pred": "1", "tokens_out": 5, "llm_calls": 0 if r.get("error") else 3, "case_id": 1,
                "turn_id": 1, "error": None, "rerank_fallback": False, **r} for r in rows]
    return build_report(results, gold, ingest_ms=INGEST, textless={"a.pdf": (2, 10)},
                        lang=lang, run_date="2026-12-22", models=model_specs({}),
                        doc_info={"a.pdf": {"kind": "pdf", "size_bytes": 1_258_291}})


def test_cost_accuracy_description_says_overall():
    # the per-type table and the pooled Fig "accuracy vs cost" differ; the description must name its scope
    from tests.test_findings import GOLD
    n = len(GOLD)
    assert re.search(rf"Text RAG: [\d,]+ tokens for overall Hit@1 [\d.]+ \(all {n} questions\)", _text(_v4_report()))
    assert re.search(rf"Text RAG：每題 [\d,]+ token，整體 Hit@1 [\d.]+（{n} 題）", _text(_v4_report("zh-TW")))


def test_textless_pages_and_doc_info_from_the_store(tmp_path):
    from eval.report import doc_info, textless_pages
    from rag_api.store import Store
    store = Store(tmp_path / "rag.db")
    case = store.create_case("case_01_d", "eval")
    file_id = store.add_file(case, "d.pdf", "pdf", "/x/d.pdf", 2_097_152)
    for no, text in enumerate(["a full page of extracted text " * 3, "  12  ", ""], 1):  # footer-only page is text-less
        store.add_page(case, file_id, no, f"/x/{no}.jpg", text)
    gold = {"q": {"doc_id": "d.pdf"}}
    results = [{"id": "q", "case_id": case}]
    assert textless_pages(tmp_path / "rag.db", results, gold) == {"d.pdf": (2, 3)}
    assert doc_info(tmp_path / "rag.db", results, gold) == {"d.pdf": {"kind": "pdf", "size_bytes": 2_097_152}}


def test_documents_table_merges_ingest():
    html = _v4_report()
    table = re.search(r"Documents, questions and ingest\..*?</table>", html, re.S).group(0)
    for cell in ("Format", "Size", "Pages without a text layer", "Ingest", "PDF", "1.2&nbsp;MB", "2 / 10 (20%)", "1.0s"):
        assert cell in table, cell
    assert "Ingest time per document" not in html


def test_efficiency_counts_runs_only():
    html = _v4_report(text_errors=True)
    table = re.search(r"Efficiency by method.*?</table>", html, re.S).group(0)
    assert "model calls" in table and "LLM calls" not in table
    text_row = re.search(r"<tr><td>Text RAG</td>(.*?)</tr>", table).group(1)
    assert text_row.endswith("<td>4</td>")  # n: d1-q1..q3 in round 1 plus the round-2 copy; b.pdf did not run
    assert "What the model calls are" in html


def _in_order(text, captions):
    positions = [text.find(c) for c in captions]
    assert all(p >= 0 for p in positions), dict(zip(captions, positions))
    assert positions == sorted(positions)


def test_main_figures_then_appendix_b():
    text = _text(_v4_report())
    _in_order(text, MAIN_CAPTIONS)
    _in_order(text[text.find("Appendix A"):], APPENDIX_B)
    assert text.find("Where the gains come from") < text.find("4 Discussion") < text.find("Appendix B")


def test_main_figures_have_data_descriptions():
    text = _text(_v4_report())
    assert "When the gold page reached the generator, answer scores were Text RAG 0.80 (n=5)" in text
    assert "Offline, text RAG needs 0.25 s per page" in text  # text extraction 0.05 + text index 0.20 (a.pdf)


def test_v3_results_still_build():
    text = _text(_report())
    assert "Hit@1 after each retrieval stage" not in text and "Retrieval (Hit@1, MRR) and answer accuracy" in text


def test_rerank_paragraph_uses_data():
    text = _text(_v4_report())
    assert "Text RAG 0.50 → 0.67" in text  # Hit@1 after page references → after rerank
    assert "1 question named a page" in text


def test_page_ref_subset_and_textless_paragraphs():
    text = _text(_v4_report())
    assert "the referenced pages held the gold page in 1 of 1" in text and "(n=1)" in text
    from tests.test_findings import GOLD, _results
    gold = {k: {**g, "id": k, "question": "q", "answer": "1", "answer_format": "Int"} for k, g in GOLD.items()}
    rows = [{"answer": "a", "pred": "1", "tokens_out": 5, "llm_calls": 3, "case_id": 1, "turn_id": 1, "error": None, **r}
            for r in _results()]
    rows = [{**r, "error": "no text found in this document", "ranked_page_nos": [], "stage_rankings": {}}
            if r["method"] == "text" and gold.get(r["id"], {}).get("doc_id") == "b.pdf" else r for r in rows]
    text = _text(build_report(rows, gold, ingest_ms={}, run_date="2026-12-22", models=model_specs({})))
    assert "1 of 2 documents (b.pdf) have no text layer" in text


def test_answer_score_counts_errors_as_zero():
    gold = {"g01": {"id": "g01", "input_type": "text", "gold_pages": [2], "doc_id": "d.pdf", "answer": "1",
                    "question": "q"},
            "g02": {"id": "g02", "input_type": "text", "gold_pages": [3], "doc_id": "e.pdf", "answer": "1",
                    "question": "q"}}
    rows = [_row(1, "g01", "text", "text", [2], score=1.0),
            {**_row(1, "g02", "text", "text", []), "error": "no text found in this document"}]
    html = build_report(rows, gold, ingest_ms={}, run_date="2026-12-22", models=model_specs({}))
    # same rule as Hit@1: a question the method could not answer counts, with 0
    assert re.search(r"<td>Text RAG</td><td>text</td><td>0\.50</td>.*?<td>0\.50</td><td>2</td>", html)


def test_v4_limitations_and_captions():
    text = _text(_v4_report())
    limits = text[text.find("5 Limitations"):text.find("6 Conclusion")]
    assert "rerank reply cannot be parsed" in limits and "counts only replies" in limits
    assert "no reference answer" not in text


def test_v4_report_zh():
    zh = _v4_report("zh-TW")
    assert "rerank" in zh and not re.search(r"Trade-off: Hit@1 against", _text(zh))


def test_report_has_two_diagrams_and_input_table():
    html = _report()
    titles = re.findall(r"<svg[^>]*><title>([^<]+)</title>", html)
    assert titles[:2] == ["Retrieval pipeline: offline indexing and online questions", "System architecture"]
    table = re.search(r"What each method embeds and searches.*?</table>", html, re.S).group(0)
    for cell in ("Text RAG", "Image RAG", "Mixed RAG", "text + image", "caption"):
        assert cell in table, cell


def test_models_table_follows_env():
    html = _report(models=model_specs({"GEN_MODEL": "openai/other-gen"}))
    table = re.search(r"Table 3\.</b>.*?</table>", html, re.S).group(0)
    assert "other-gen" in table and "Qwen4" not in table


def test_rrf_finding_uses_data():
    gold = {"g01": {"id": "g01", "input_type": "text+image", "gold_pages": [2], "question": "q", "doc_id": "d.pdf",
                    "answer": "1"}}
    results = [_row(1, "g01", "text+image", "text", [1, 3]), _row(1, "g01", "text+image", "image", [2, 1]),
               _row(1, "g01", "text+image", "mix", [1, 2])]  # mixed RAG behind image RAG
    text = _text(build_report(results, gold, ingest_ms={}, textless={"d.pdf": (10, 15)}, run_date="2026-12-21"))
    assert "10 of 15" in text and "did not combine" in text


def test_accuracy_rows_round_one():
    html = _report()
    assert re.search(r"<td>Text RAG</td><td>text</td><td>1\.00</td>", html)
    assert re.search(r"<td>Image RAG</td><td>text</td><td>0\.00</td>", html)
    assert re.search(r"<td>Image RAG</td><td>image</td><td>1\.00</td>", html)
    assert "2.0s" in html  # text total latency = median(1000, 1000, 3000, 3000) over all rounds


def test_conclusions_follow_the_data():
    """When text RAG wins and mixed RAG is not behind, the report must not claim the opposite."""
    gold = {"g01": {"id": "g01", "input_type": "text+image", "gold_pages": [2], "question": "q", "doc_id": "d.pdf",
                    "answer": "1"}}
    results = [_row(1, "g01", "text+image", "text", [2, 1], score=1.0),
               _row(1, "g01", "text+image", "image", [1, 2], score=0.0),
               _row(1, "g01", "text+image", "mix", [2, 1], score=1.0)]
    text = _text(build_report(results, gold, ingest_ms={}, textless={"d.pdf": (0, 3)}, run_date="2026-12-21"))
    assert "Text RAG and Mixed RAG had the highest overall Hit@1" in text
    assert "did not combine" not in text
    assert "image retrieval was the most robust" not in text


def test_english_report_has_no_cjk():
    assert not re.search(r"[\u4e00-\u9fff]", _report())


def test_zh_tw_report():
    zh = _report("zh-TW")
    assert 'lang="zh-Hant"' in zh and "個人實驗" in zh
    assert re.search(r"<td>Image RAG</td><td>圖片題</td><td>1\.00</td>", zh)


def test_zh_tw_report_has_no_english_templates():
    # every sentence template and table label has a zh-TW form; only names and units stay in English
    zh = _v4_report("zh-TW")
    text = _text(zh)
    for english in ("tokens for Hit@1", "Pages retrieved per method", "judge (answer extraction)", "— Image RAG",
                    "<th>method</th>", "<th>input</th>", "在這個小型個人實驗中"):
        assert english not in zh and english not in text, english
    for chinese in ("<th>方法</th>", "<th>輸入類型</th>", "每種方法檢索的頁數", "評分（抽出答案）", "本個人實驗執行於"):
        assert chinese in zh, chinese
    assert "並非獨立。 " not in text and "最佳者為：" not in text and "。 只看" not in text


def test_bar_chart_svg():
    svg = bar_chart(["a", "b"], {"text": [0.5, None]}, y_label="Hit@1")
    assert svg.startswith("<svg") and "n/a" in svg
    assert svg.count('class="bar"') == 1
    assert svg.count('class="swatch"') == 1


def test_bar_chart_ticks_are_round_numbers():
    svg = bar_chart(["tokens in"], {"text": [650.0], "mix": [2778.0]}, y_label="tokens", fmt="{:.0f}")
    ticks = re.findall(r'text-anchor="end" fill="#5a6478">([\d.]+)</text>', svg)
    assert ticks == ["0", "1000", "2000", "3000"]


def test_bar_chart_labels_zero_values():
    svg = bar_chart(["a"], {"text": [0.0], "image": [1.0]}, y_label="Hit@1", y_max=1.0)
    assert 'class="zero"' in svg
