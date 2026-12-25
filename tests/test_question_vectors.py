import json

import numpy as np
import pytest
from PIL import Image

from eval import question_vectors as qv
from rag_api import index
from rag_api.gateway import Usage
from rag_api.pipelines import Query, run_turn
from tests.fakes import FakeGateway


async def _eval_case(store, tmp_path, gw, with_chunks=True):
    """One indexed eval case with a text question (g01) and a text+image question (g02), both answered by `gw`."""
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir(exist_ok=True)
    case = store.create_case("eval-doc", "eval")
    file_id = store.add_file(case, "doc.pdf", "pdf", "upload")
    for no, text in enumerate(("alpha", "bravo", "charlie"), 1):
        img = tmp_path / f"p{no}.png"
        Image.new("RGB", (40 + no, 50), "white").save(img)
        page = store.add_page(case, file_id, no, str(img), text)
        if with_chunks:
            store.add_chunks(case, page, [text])
    await index.build_case_index(store, gw, case)
    picture = tmp_path / "q.png"
    Image.new("RGB", (30, 30), "red").save(picture)
    gold, results = [], []
    for qid, image in (("g01", None), ("g02", picture)):
        turn = store.add_turn(case, "bravo", str(image) if image else None)
        await run_turn(store, gw, case, turn, Query("bravo", image))
        gold.append({"id": qid, "input_type": "text+image" if image else "text", "gold_pages": [2], "answer": "42"})
        results += [{"round": 1, "id": qid, "method": m, "turn_id": turn, "case_id": case, "ranked_page_nos": [2],
                     "stage_rankings": {"retrieve": [2]}} for m in ("text", "image", "mix")]
    (eval_dir / "goldset.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gold))
    (eval_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    gw.calls.clear()
    return eval_dir


def _sent(gw):
    return [(kind, alias, json.dumps(payload, sort_keys=True)) for kind, alias, payload, _ in gw.calls]


async def test_sends_exactly_what_the_pipelines_sent(store, tmp_path):
    gw = FakeGateway()
    eval_dir = await _eval_case(store, tmp_path, gw)
    questions = qv.load_questions(store, eval_dir)
    await run_turn(store, gw, 1, store.add_turn(1, "bravo", str(tmp_path / "q.png")), Query("bravo", tmp_path / "q.png"))
    pipeline = {c for c in _sent(gw) if c[0].startswith("embed") or "Describe this image" in c[2]}
    gw.calls.clear()
    await qv.collect(gw, questions, tmp_path / "v.jsonl", only=["g02"])
    assert len(gw.calls) == 3 and set(_sent(gw)) == pipeline


async def test_finished_questions_are_not_paid_for_again(store, tmp_path):
    gw, out = FakeGateway(), tmp_path / "v.jsonl"
    questions = qv.load_questions(store, await _eval_case(store, tmp_path, gw))
    await qv.collect(gw, questions, out, only=["g01"])
    assert [c[0] for c in gw.calls] == ["embed_multimodal", "embed_text"]
    gw.calls.clear()
    await qv.collect(gw, questions, out)
    assert [c[0] for c in gw.calls] == ["embed_multimodal", "chat", "embed_text"]  # g02 only
    gw.calls.clear()
    await qv.collect(gw, questions, out)
    assert gw.calls == []


async def test_a_paid_caption_survives_a_failed_embedding(store, tmp_path):
    gw, out = FakeGateway(), tmp_path / "v.jsonl"
    questions = qv.load_questions(store, await _eval_case(store, tmp_path, gw))
    embed = gw.embed_text

    async def down(*args, **kwargs):
        raise RuntimeError("embedding down")
    gw.embed_text = down
    with pytest.raises(RuntimeError):
        await qv.collect(gw, questions, out, only=["g02"])
    gw.embed_text = embed
    gw.calls.clear()
    await qv.collect(gw, questions, out, only=["g02"])
    assert [c[0] for c in gw.calls] == ["embed_text"]


async def test_rows_record_usage_model_date_and_caption(store, tmp_path):
    gw, out = FakeGateway(), tmp_path / "v.jsonl"
    await qv.collect(gw, qv.load_questions(store, await _eval_case(store, tmp_path, gw)), out)
    rows = {(r["id"], r["step"]): r for r in qv.load_rows(out)}
    assert set(rows) == {("g01", "image"), ("g01", "text"), ("g02", "image"), ("g02", "caption"), ("g02", "text")}
    assert rows["g02", "caption"]["caption"] == "a diagram"
    assert rows["g02", "caption"]["tokens_in"] == 50 and rows["g02", "caption"]["tokens_out"] == 3
    assert all(r["model"] and len(r["date"]) == 10 and r["calls"] == 1 for r in rows.values())
    assert np.linalg.norm(rows["g01", "text"]["vector"]) == pytest.approx(1)


async def test_stops_before_a_call_that_would_pass_the_cap(store, tmp_path):
    gw, out = FakeGateway(), tmp_path / "v.jsonl"
    questions = qv.load_questions(store, await _eval_case(store, tmp_path, gw))
    caps = {"image": 1, "text": 1000}  # every fake image embedding costs 1 token
    with pytest.raises(qv.BudgetReached):
        await qv.collect(gw, questions, out, caps=caps)
    assert [r["id"] for r in qv.load_rows(out) if r["step"] == "image"] == ["g01"]
    gw.calls.clear()
    with pytest.raises(qv.BudgetReached):  # the total carries over to the next run
        await qv.collect(gw, questions, out, caps=caps)
    assert gw.calls == []


async def test_the_cap_counts_what_the_next_call_is_expected_to_cost(store, tmp_path):
    gw, out = FakeGateway(), tmp_path / "v.jsonl"
    questions = qv.load_questions(store, await _eval_case(store, tmp_path, gw))
    with pytest.raises(qv.BudgetReached):  # the recorded caption cost 53 tokens
        await qv.collect(gw, questions, out, only=["g02"], caps={"image": 1000, "text": 52})
    assert [c[0] for c in gw.calls] == ["embed_multimodal"]


async def test_stops_when_a_reply_reports_no_usage(store, tmp_path):
    gw, out = FakeGateway(), tmp_path / "v.jsonl"
    questions = qv.load_questions(store, await _eval_case(store, tmp_path, gw))
    embed = gw.embed_multimodal

    async def silent(items, *, tags):
        return (await embed(items, tags=tags))[0], Usage(0, 0, 1)
    gw.embed_multimodal = silent
    with pytest.raises(qv.BudgetReached, match="no token usage"):
        await qv.collect(gw, questions, out)
    assert len(qv.load_rows(out)) == 1  # what was paid for is kept


async def test_writes_no_events(store, tmp_path):
    gw = FakeGateway()
    questions = qv.load_questions(store, await _eval_case(store, tmp_path, gw))
    before = [store.events_after(t["id"], 0) for t in store.list_turns(1)]
    await qv.collect(gw, questions, tmp_path / "v.jsonl")
    assert [store.events_after(t["id"], 0) for t in store.list_turns(1)] == before


async def test_documents_without_text_get_no_text_vector(store, tmp_path):
    gw, out = FakeGateway(), tmp_path / "v.jsonl"
    eval_dir = await _eval_case(store, tmp_path, gw, with_chunks=False)
    await qv.collect(gw, qv.load_questions(store, eval_dir), out)
    assert {r["step"] for r in qv.load_rows(out)} == {"image"}


async def test_similarity_difference_against_the_record(store, tmp_path):
    gw, out = FakeGateway(), tmp_path / "v.jsonl"
    questions = qv.load_questions(store, await _eval_case(store, tmp_path, gw))
    await qv.collect(gw, questions, out)
    vectors = {(r["id"], r["step"]): r.get("vector") for r in qv.load_rows(out)}
    assert qv.max_difference(questions[0], "image", vectors["g01", "image"]) <= 1e-4
    assert qv.max_difference(questions[0], "text", vectors["g01", "text"]) <= 1e-4
    # "bravo" matches its own chunk exactly, so the opposite vector is off by 2 there
    assert qv.max_difference(questions[0], "text", -np.asarray(vectors["g01", "text"])) == pytest.approx(2)
