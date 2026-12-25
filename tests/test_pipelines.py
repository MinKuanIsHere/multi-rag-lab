import re
from pathlib import Path

import pytest

from rag_api import config, index, pipelines
from rag_api.pipelines import Query, rrf, run_turn
from tests.fakes import FakeGateway

METHODS = ("text", "image", "mix")


@pytest.fixture(autouse=True)
def no_real_images(monkeypatch):
    fake = lambda path, max_width=1024: f"data:{path}"
    monkeypatch.setattr(index, "image_data_url", fake)
    monkeypatch.setattr(pipelines, "image_data_url", fake)


async def _case(store, gw, texts=("alpha", "bravo", "charlie", "delta"), with_chunks=True):
    case = store.create_case("c")
    file_id = store.add_file(case, "doc.pdf", "pdf", "upload")
    for no, text in enumerate(texts, 1):
        page = store.add_page(case, file_id, no, f"/nonexistent/{no}.jpg", text)
        if with_chunks:
            store.add_chunks(case, page, [text])
    await index.build_case_index(store, gw, case)
    return case


async def _run(store, gw, case, query):
    turn = store.add_turn(case, query.text, str(query.image_path) if query.image_path else None)
    gw.calls.clear()
    await run_turn(store, gw, case, turn, query)
    return turn, store.events_after(turn, 0)


def _steps(events, method):
    return [e["step"] for e in events if e["method"] == method and e["type"] == "step_start"]


def test_fuse_imputes_textless():
    from rag_api.pipelines import fuse
    assert fuse([1, 2], [3, 1], {3})[0] == 3
    assert fuse([1, 2], [3, 1], set()) == rrf([[1, 2], [3, 1]])


def test_rrf_values():
    assert rrf([[1, 2, 3], [3, 1]]) == [1, 3, 2]


async def test_each_method_emits_ordered_steps(store):
    gw = FakeGateway()
    case = await _case(store, gw)
    turn, events = await _run(store, gw, case, Query("bravo?", None))
    for m in METHODS:
        assert _steps(events, m) == ["embed_query", "retrieve", "rerank", "generate"]
        done = [e for e in events if e["method"] == m and e["type"] == "done"]
        assert len(done) == 1 and done[0]["tokens"]["in"] > 0
        retrieval = [e for e in events if e["method"] == m and e["type"] == "retrieval"][-1]
        assert len(retrieval["pages"]) == config.RETRIEVE_N - 1  # the case has only 4 pages
        assert retrieval["pages"][0]["thumb"] == f"/cases/{case}/pages/{retrieval['pages'][0]['page_id']}.jpg"
    assert sorted(r["method"] for r in store.list_results(case)) == sorted(METHODS)


async def test_caption_only_when_image_present(store):
    gw = FakeGateway()
    case = await _case(store, gw)
    _, events = await _run(store, gw, case, Query(None, Path("/tmp/q.png")))
    assert _steps(events, "text")[0] == "caption"
    assert _steps(events, "mix")[0] == "caption"
    assert "caption" not in _steps(events, "image")


async def test_same_generation_settings_for_all_methods(store):
    gw = FakeGateway()
    case = await _case(store, gw)
    await _run(store, gw, case, Query("bravo?", None))
    gens = [c for c in gw.calls if c[0] == "chat_stream"]
    assert len(gens) == 3
    assert {c[1] for c in gens} == {"gen"}
    assert len({c[2][0]["content"] for c in gens}) == 1  # identical system prompt
    for _, _, messages, _ in gens:
        user = messages[1]["content"]
        text = " ".join(p["text"] for p in user if p["type"] == "text")
        assert len(set(re.findall(r"\[p\.\d+\]", text))) == config.CONTEXT_K


async def test_one_method_failure_isolated(store):
    gw = FakeGateway()
    case = await _case(store, gw)
    gw.fail_multimodal = True
    _, events = await _run(store, gw, case, Query("bravo?", None))
    for m in ("image", "mix"):
        assert any(e["method"] == m and e["type"] == "error" for e in events)
        assert any(e["method"] == m and e["type"] == "done" for e in events)
    answer = "".join(e["delta"] for e in events if e["method"] == "text" and e["type"] == "token")
    assert answer == "第2頁。"


async def test_stalled_model_call_times_out(store, monkeypatch):
    import asyncio

    class StalledGateway(FakeGateway):
        async def chat_stream(self, messages, *, alias, tags):
            yield "first words"
            await asyncio.sleep(3600)  # the upstream stream stops sending, as during the 130-minute stall

    gw = StalledGateway()
    case = await _case(store, gw)
    monkeypatch.setattr(config, "METHOD_TIMEOUT_S", 0.2)
    _, events = await _run(store, gw, case, Query("bravo?", None))
    for m in METHODS:
        errors = [e for e in events if e["method"] == m and e["type"] == "error"]
        assert errors and "timed out" in errors[0]["message"]
        assert any(e["method"] == m and e["type"] == "done" for e in events)


async def test_stale_index_page_ids_are_skipped(store):
    gw = FakeGateway()
    case = await _case(store, gw)
    gone = store.list_pages(case)[0]
    store._exec("DELETE FROM pages WHERE id=?", (gone["id"],))  # the index still lists it, as during a re-index
    _, events = await _run(store, gw, case, Query("alpha?", None))
    assert not [e for e in events if e["type"] == "error"]
    for e in events:
        if e["type"] == "retrieval":
            assert gone["id"] not in [p["page_id"] for p in e["pages"]]


async def test_scanned_pdf_text_method_reports_no_text(store):
    gw = FakeGateway()
    case = await _case(store, gw, with_chunks=False)
    _, events = await _run(store, gw, case, Query("what is shown?", None))
    errors = [e for e in events if e["type"] == "error"]
    assert [(e["method"], e["message"]) for e in errors] == [("text", "no text found in this document")]
    assert any(e["method"] == "image" and e["type"] == "token" for e in events)


# --- v4: stages, page references, rerank -------------------------------------------------------------------
def _stages(events, method):
    return [e for e in events if e["method"] == method and e["type"] == "retrieval"]


def _rerank_call(gw, method):
    calls = [c for c in gw.calls if c[0] == "chat" and c[3]["stage"] == "rerank" and c[3]["method"] == method]
    assert len(calls) == 1 and calls[0][1] == "gen"
    return calls[0][2]


def _parts(messages):
    return messages[1]["content"]


async def test_stage_events(store):
    gw = FakeGateway()
    case = await _case(store, gw)
    _, events = await _run(store, gw, case, Query("bravo?", None))
    for m in ("text", "image"):
        assert [e["stage"] for e in _stages(events, m)] == ["retrieve", "page_ref", "rerank"]
    assert [e["stage"] for e in _stages(events, "mix")] == ["retrieve_plain", "retrieve", "page_ref", "rerank"]


async def test_rerank_reorders(store):
    gw = FakeGateway(rerank_reply='{"ranking": [2, 1]}')
    case = await _case(store, gw, texts=("alpha", "bravo"))
    _, events = await _run(store, gw, case, Query("bravo?", None))
    for m in METHODS:
        stages = {e["stage"]: [p["page_id"] for p in e["pages"]] for e in _stages(events, m)}
        assert stages["rerank"] == stages["page_ref"][::-1]


async def test_rerank_modality(store):
    gw = FakeGateway()
    case = await _case(store, gw, texts=("alpha zulu-marker", "bravo", "charlie"))
    await _run(store, gw, case, Query("what?", None))
    text_parts = _parts(_rerank_call(gw, "text"))
    assert not [p for p in text_parts if p["type"] == "image_url"]
    assert any("zulu-marker" in p.get("text", "") for p in text_parts)
    image_parts = _parts(_rerank_call(gw, "image"))
    assert len([p for p in image_parts if p["type"] == "image_url"]) == 3
    assert not any("zulu-marker" in p.get("text", "") for p in image_parts)
    mix_parts = _parts(_rerank_call(gw, "mix"))
    assert [p for p in mix_parts if p["type"] == "image_url"]
    assert any("zulu-marker" in p.get("text", "") for p in mix_parts)


async def test_rerank_fallback_event(store):
    gw = FakeGateway(rerank_reply="no idea")
    case = await _case(store, gw)
    _, events = await _run(store, gw, case, Query("bravo?", None))
    for m in METHODS:
        assert len([e for e in events if e["method"] == m and e["type"] == "rerank_fallback"]) == 1
        stages = {e["stage"]: e["pages"] for e in _stages(events, m)}
        assert stages["rerank"] == stages["page_ref"]


async def test_page_ref_added(store):
    gw = FakeGateway()
    case = await _case(store, gw, texts=("alpha", "bravo", "charlie"))
    first = store.list_pages(case)[0]["id"]
    _, events = await _run(store, gw, case, Query("解析第一頁", None))
    for m in METHODS:
        page_ref = next(e for e in _stages(events, m) if e["stage"] == "page_ref")
        assert page_ref["pages"][0]["page_id"] == first and page_ref["refs"] == [first]


async def test_small_document(store):
    gw = FakeGateway()
    case = await _case(store, gw, texts=("alpha", "bravo", "charlie"))
    await _run(store, gw, case, Query("bravo?", None))
    for m in METHODS:
        labels = [p["text"] for p in _parts(_rerank_call(gw, m)) if p.get("text", "").startswith("[candidate")]
        assert labels == ["[candidate 1]", "[candidate 2]", "[candidate 3]"]


async def test_answer_text_is_what_the_answer_step_sends(store):
    gw = FakeGateway()
    case = await _case(store, gw, texts=("alpha " * 600, "bravo", ""), with_chunks=False)
    first = store.list_pages(case)[0]
    store.add_chunks(case, first["id"], ["alpha one", "alpha two"])
    await index.build_case_index(store, gw, case)
    await _run(store, gw, case, Query("bravo?", None))
    chunks = store.list_chunks(case)
    for m in ("text", "mix"):
        call = next(c for c in gw.calls if c[3]["stage"] == "generate" and c[3]["method"] == m)
        sent = {p["text"] for p in call[2][1]["content"] if p.get("text", "").startswith("[p.")}
        texts = {p["page_no"]: pipelines.answer_text(m, p, chunks) for p in store.list_pages(case)}
        assert texts[1] in sent and sent <= set(texts.values())
        assert texts[2] == "[p.2] bravo" and texts[3] == "[p.3] "
        assert texts[1] == ("[p.1] alpha one\nalpha two" if m == "text" else f"[p.1] {('alpha ' * 600)[:3000]}")


async def test_image_only_question_text(store):
    gw = FakeGateway()
    case = await _case(store, gw)
    await _run(store, gw, case, Query(None, Path("/tmp/q.png")))
    calls = [c for c in gw.calls if c[3]["stage"] in ("rerank", "generate")]
    assert len(calls) == 6
    for _, _, messages, _ in calls:
        text = " ".join(p.get("text", "") for p in messages[1]["content"])
        assert "Which page of the document shows this image?" in text
    text_gen = next(c for c in calls if c[3]["stage"] == "generate" and c[3]["method"] == "text")
    assert "a diagram" in " ".join(p.get("text", "") for p in text_gen[2][1]["content"])  # its caption
