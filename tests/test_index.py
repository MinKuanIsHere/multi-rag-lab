from rag_api import index
from tests.fakes import FakeGateway, onehot


def _case_with_pages(store, title, texts):
    case = store.create_case(title)
    file_id = store.add_file(case, f"{title}.pdf", "pdf", "upload")
    page_ids = []
    for no, text in enumerate(texts, 1):
        page_id = store.add_page(case, file_id, no, f"/nonexistent/{title}-{no}.jpg", text)
        store.add_chunks(case, page_id, [text])
        page_ids.append(page_id)
    return case, file_id, page_ids


async def test_case_isolation(store, monkeypatch):
    monkeypatch.setattr(index, "image_data_url", lambda path: f"data:{path}")
    gw = FakeGateway()
    a, _, a_pages = _case_with_pages(store, "A", ["apple"])
    b, _, b_pages = _case_with_pages(store, "B", ["banana"])
    await index.build_case_index(store, gw, a)
    await index.build_case_index(store, gw, b)

    hits = index.search_text(b, onehot("apple"), 5)

    assert {page for page, _ in hits}.isdisjoint(a_pages)
    assert {page for page, _ in hits} <= set(b_pages)


async def test_index_build_records_steps(store, monkeypatch):
    monkeypatch.setattr(index, "image_data_url", lambda path: f"data:{path}")
    case, _, _ = _case_with_pages(store, "A", ["apple", "pear"])
    steps = {}
    await index.build_case_index(store, FakeGateway(), case, steps=steps)
    assert steps["text_index_calls"] == 1 and steps["image_index_calls"] == 1  # one batch each
    assert steps["text_index_tokens"] == 2 and steps["image_index_tokens"] == 2  # the fake bills one token per item
    assert steps["text_index_ms"] >= 0 and steps["image_index_ms"] >= 0


async def test_text_search_dedupes_pages(store, monkeypatch):
    monkeypatch.setattr(index, "image_data_url", lambda path: f"data:{path}")
    case, file_id, (p1,) = _case_with_pages(store, "A", ["one"])
    store.add_chunks(case, p1, ["two", "three"])
    p2 = store.add_page(case, file_id, 2, "/nonexistent/A-2.jpg", "four")
    store.add_chunks(case, p2, ["four"])
    await index.build_case_index(store, FakeGateway(), case)

    hits = index.search_text(case, onehot("four"), 5)

    assert [page for page, _ in hits] == [p2, p1]


async def test_rebuild_after_file_delete(store, monkeypatch):
    monkeypatch.setattr(index, "image_data_url", lambda path: f"data:{path}")
    gw = FakeGateway()
    case, file_a, a_pages = _case_with_pages(store, "A", ["apple"])
    file_b = store.add_file(case, "B.pdf", "pdf", "upload")
    kept = store.add_page(case, file_b, 1, "/nonexistent/B-1.jpg", "banana")
    store.add_chunks(case, kept, ["banana"])
    await index.build_case_index(store, gw, case)

    store.delete_file(file_a)
    await index.build_case_index(store, gw, case)

    assert [p for p, _ in index.search_text(case, onehot("apple"), 5)] == [kept]
    assert [p for p, _ in index.search_image(case, onehot("x"), 5)] == [kept]


def test_missing_index_returns_empty(store):
    case = store.create_case("empty")
    assert index.search_text(case, onehot("x"), 5) == []
    assert index.search_image(case, onehot("x"), 5) == []
