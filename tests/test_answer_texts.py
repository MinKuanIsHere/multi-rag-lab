"""The page text shown under Text RAG and Mixed RAG in the showcase, and the check that compares it with the pipeline."""
import json
import sqlite3

import pytest
from PIL import Image

from eval import showcase
from rag_api import config, index, pipelines
from rag_api.pipelines import MIX_PAGE_TEXT_CHARS, Query, run_turn
from tests.fakes import FakeGateway

LONG = "long " * 700  # 3,500 characters: more than mixed RAG gives the model
LAYERED = (LONG, "alpha <b>&amp;\n  two  spaces\n# not a heading\f", "\f", "delta " * 5, "echo " * 5)


async def _eval_case(store, tmp_path, texts, query_images):
    """An evaluation case whose events were recorded by the real pipelines; the ranking starts with pages 3, 1 and 2."""
    case = store.create_case("eval-doc", "eval")
    file_id = store.add_file(case, "doc.pdf", "pdf", "upload")
    pages = []
    for no, text in enumerate(texts, 1):
        img = tmp_path / f"c{case}-p{no}.jpg"
        Image.new("RGB", (40, 50), (no * 30, 0, 0)).save(img)
        pages.append(store.add_page(case, file_id, no, str(img), text))
        if text.strip():  # two overlapping chunks, so text RAG's text differs from the page text
            store.add_chunks(case, pages[-1], [text[:20], text[10:]])
    gw = FakeGateway()
    await index.build_case_index(store, gw, case)
    original = pipelines._Run.page_refs_and_rerank

    async def ranked(run):
        run.ranking = [pages[2], pages[0], pages[1]]
        await original(run)

    rows = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipelines._Run, "page_refs_and_rerank", ranked)
        for i, image in enumerate(query_images):
            turn = store.add_turn(case, f"question {i}", str(image) if image else None)
            await run_turn(store, gw, case, turn, Query(f"question {i}", image))
            rows.append({"round": 1, "id": f"c{case}q{i}", "turn_id": turn, "case_id": case})
    return rows


@pytest.fixture
async def built(store, tmp_path):
    """(html, eval_dir, database path) of a showcase with one case that has a text layer and one that has none."""
    eval_dir, query = tmp_path / "eval", tmp_path / "q.png"
    eval_dir.mkdir()
    Image.new("RGB", (20, 20), "red").save(query)
    runs = await _eval_case(store, tmp_path, LAYERED, [None, query])
    runs += await _eval_case(store, tmp_path, ("\f", "", " \n"), [None])
    (eval_dir / "goldset.jsonl").write_text("".join(json.dumps(
        {"id": r["id"], "input_type": "text", "doc_id": "doc.pdf", "question": "q", "gold_pages": [1], "answer": "a"}) + "\n"
        for r in runs))
    (eval_dir / "results.jsonl").write_text("".join(json.dumps(
        {**r, "method": m, "ranked_page_nos": [1], "stage_rankings": {}, "score": 1.0, "pred": "a"}) + "\n"
        for r in runs for m in pipelines.METHODS))
    return showcase.build_showcase(store, eval_dir, "<h1>o</h1>"), eval_dir, tmp_path / "rag.db"


def _texts(html):
    return showcase.embedding_map.page_data(html)["texts"]


def _with_texts(html, change):
    data = showcase.embedding_map.page_data(html)
    change(data["texts"])
    start = html.index(">", html.index('<script id="showcase-data"')) + 1
    return html[:start] + json.dumps(data).replace("<", "\\u003c") + html[html.index("</script>", start):]


def _ok(results):
    return all(ok for _, ok, _ in results)


async def test_texts_are_what_each_method_reads_and_only_for_used_pages(built):
    texts = _texts(built[0])
    assert texts["text"] == {"p3": "[p.3] \f", "p1": f"[p.1] {LONG[:20]}\n{LONG[10:]}",
                             "p2": f"[p.2] {LAYERED[1][:20]}\n{LAYERED[1][10:]}"}
    assert texts["mix"] == {"p3": "[p.3] \f", "p1": f"[p.1] {LONG[:3000]}", "p2": f"[p.2] {LAYERED[1]}"}


async def test_texts_say_what_was_cut_and_which_cases_have_no_text(built):
    texts = _texts(built[0])
    assert texts["pages"] == config.CONTEXT_K and texts["mix_chars"] == MIX_PAGE_TEXT_CHARS
    assert texts["cut"] == ["p1"] and texts["no_text_layer"] == [2]


# The checks run the pipeline in an event loop of their own, so these tests are not async.
def test_check_passes_and_leaves_the_database_alone(built):
    html, eval_dir, db_path = built
    before = db_path.read_bytes()
    results = showcase.check(html, eval_dir, db_path)
    assert _ok(results), results
    assert "text 6, mix 6" in results[0][2]  # 2 questions x 3 pages for each method
    assert db_path.read_bytes() == before


@pytest.mark.parametrize("change", [
    pytest.param(lambda t: t["text"].update(p1=t["text"]["p1"] + " "), id="one more character"),
    pytest.param(lambda t: t["mix"].pop("p2"), id="missing page"),
    pytest.param(lambda t: t["mix"].update(p5="[p.5] echo"), id="unused page"),
    pytest.param(lambda t: t["cut"].clear(), id="missing cut note"),
    pytest.param(lambda t: t["cut"].append("p2"), id="wrong cut note"),
    pytest.param(lambda t: t.update(mix_chars=2000), id="wrong limit"),
    pytest.param(lambda t: t.update(pages=2), id="too few pages"),
    pytest.param(lambda t: t["no_text_layer"].clear(), id="missing no-text note"),
    pytest.param(lambda t: t["no_text_layer"].append(1), id="case with text called empty"),
])
def test_check_catches_a_wrong_page(built, change):
    html, eval_dir, db_path = built
    assert not _ok(showcase.check(_with_texts(html, change), eval_dir, db_path))


def test_check_catches_a_pipeline_that_sends_something_else(built, monkeypatch):
    evidence = pipelines._Run.evidence
    monkeypatch.setattr(pipelines._Run, "evidence", lambda self, pid, for_rerank: [
        {**p, "text": p["text"].upper()} if p["type"] == "text" else p for p in evidence(self, pid, for_rerank)])
    assert not _ok(showcase.check(*built))


def test_check_catches_a_ranking_that_differs_from_the_record(built):
    html, eval_dir, db_path = built
    db = sqlite3.connect(db_path)
    for turn, seq, js in db.execute("SELECT turn_id, seq, json FROM events").fetchall():
        event = json.loads(js)
        if event.get("stage") == "rerank":
            event["pages"].reverse()
            db.execute("UPDATE events SET json=? WHERE turn_id=? AND seq=?", (json.dumps(event), turn, seq))
    db.commit()
    db.close()
    assert not _ok(showcase.check(html, eval_dir, db_path))
