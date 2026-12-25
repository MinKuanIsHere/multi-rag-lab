import json
import re

import numpy as np
import pytest

from eval import embedding_map as em
from eval import question_vectors as qv
from eval.showcase import build_showcase
from tests.fakes import FakeGateway
from tests.test_question_vectors import _eval_case


def _clusters(per=12, dim=32, seed=3):
    """Three tight groups of unit vectors."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(3, dim))
    x = np.vstack([c + 0.15 * rng.normal(size=(per, dim)) for c in centres])
    return x / np.linalg.norm(x, axis=1, keepdims=True)


async def _mapped(store, tmp_path):
    gw = FakeGateway()
    eval_dir = await _eval_case(store, tmp_path, gw)
    await qv.collect(gw, qv.load_questions(store, eval_dir), eval_dir / qv.FILE)
    data = em.build(store, eval_dir)
    (eval_dir / em.FILE).write_text(json.dumps(data))
    return eval_dir, data


# --- layout ---------------------------------------------------------------------------------------------------------
def test_tsne_is_reproducible_and_keeps_groups_together():
    x = _clusters()
    y = em.tsne(x)
    assert np.array_equal(y, em.tsne(x))
    d = ((y[:, None] - y[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    assert all(n // 12 == i // 12 for i, row in enumerate(d) for n in np.argsort(row)[:5])


def test_tsne_separates_identical_vectors():
    x = _clusters()
    x[1] = x[0]
    y = em.tsne(x)
    assert np.isfinite(y).all() and not np.array_equal(y[0], y[1])


@pytest.mark.parametrize("n", [1, 2, 5])
def test_layout_of_very_few_vectors(n):
    y = em.layout(_clusters()[:n])
    assert y.shape == (n, 2) and np.isfinite(y).all()


def test_a_question_lands_in_the_group_it_resembles():
    x = _clusters()
    y = em.layout(x)
    question = x[12:24].mean(0)
    star = em.place(x, y, question[None] / np.linalg.norm(question))[0]
    near = np.argsort(((y - star) ** 2).sum(1))[:5]
    assert set(near // 12) == {1}


def test_a_star_stands_where_its_neighbours_match_best_and_covers_no_dot():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(40, 16)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = em.layout(x)
    size = np.ptp(y, axis=0).max()
    questions = x[:5] + 0.3 * x[5:10]
    questions /= np.linalg.norm(questions, axis=1, keepdims=True)
    for question, star in zip(questions, em.place(x, y, questions), strict=True):
        to_dots = np.sqrt(((y - star) ** 2).sum(1))
        assert to_dots.min() >= em.CLEARANCE * size
        shared = em.shared_neighbours(y, star, x @ question)
        elsewhere = y.min(0) + rng.random((300, 2)) * np.ptp(y, axis=0)
        assert np.mean([em.shared_neighbours(y, at, x @ question) <= shared for at in elsewhere]) > 0.98


def test_scaling_keeps_the_aspect_ratio():
    # stretching one axis would change which dots are nearest, and with it the accuracy the page states
    out = em.to_unit_square(np.array([[0, 0], [10, 0], [0, 2.0]]))
    assert out.min() >= 0 and out.max() <= 1
    assert np.ptp(out[:, 0]) == pytest.approx(5 * np.ptp(out[:, 1]))


def test_shared_neighbours_counts_the_overlap():
    dots = np.array([[i, 0.0] for i in range(10)])
    sims = np.array([.9, .8, .7, .1, .1, .1, .1, .1, .6, .5])  # most similar: 0 1 2 8 9; nearest: 0 1 2 3 4
    assert em.shared_neighbours(dots, np.zeros(2), sims) == 3


# --- the data file --------------------------------------------------------------------------------------------------
async def test_build_describes_both_indexes(store, tmp_path):
    _, data = await _mapped(store, tmp_path)
    case = data["cases"]["1"]
    assert [d["no"] for d in case["image"]["dots"]] == [1, 2, 3] and "text" not in case["image"]["dots"][0]
    assert [d["text"] for d in case["text"]["dots"]] == ["alpha", "bravo", "charlie"]
    turns = [str(t["id"]) for t in store.list_turns(1)]
    for name in ("image", "text"):
        assert list(case[name]["questions"]) == turns
        for q in case[name]["questions"].values():
            assert len(q["sims"]) == 3 and len(q["xy"]) == 2
    first = case["text"]["questions"][turns[0]]
    assert first["sims"][1] == pytest.approx(1) and first["hits"][0] == 1  # "bravo" is its own best chunk
    assert "caption" not in first and case["text"]["questions"][turns[1]]["caption"] == "a diagram"
    assert data["models"]["text"] and data["models"]["image"]


async def test_build_without_a_text_index(store, tmp_path):
    gw = FakeGateway()
    eval_dir = await _eval_case(store, tmp_path, gw, with_chunks=False)
    await qv.collect(gw, qv.load_questions(store, eval_dir), eval_dir / qv.FILE)
    data = em.build(store, eval_dir)
    assert data["cases"]["1"]["text"] is None and data["cases"]["1"]["image"]["questions"]


async def test_build_needs_every_question(store, tmp_path):
    gw = FakeGateway()
    eval_dir = await _eval_case(store, tmp_path, gw)
    await qv.collect(gw, qv.load_questions(store, eval_dir), eval_dir / qv.FILE, only=["g01"])
    with pytest.raises(SystemExit, match="g02"):
        em.build(store, eval_dir)


def test_hits_are_the_most_similar_chunk_of_each_recorded_page():
    assert em.best_rows([7, 7, 8, 8], np.array([.1, .4, .9, .2]), [8, 7]) == [2, 1]


def test_missed_gold_page_is_ranked_among_all_pages():
    pages = {1: 11, 2: 12, 3: 13, 4: 14}  # page id -> page number
    rows, sims = [1, 2, 2, 3], np.array([.9, .2, .5, .6])
    recorded = [(1, .9)]
    assert em.missed_gold(pages, rows, sims, recorded, [12]) == [{"no": 12, "rank": 3, "sim": .5}]
    assert em.missed_gold(pages, rows, sims, recorded, [11]) == []
    assert em.missed_gold(pages, rows, sims, recorded, [14]) == [{"no": 14, "rank": None, "sim": None}]  # no chunk


def test_missed_gold_page_never_ranks_inside_the_recorded_top():
    # a regenerated caption can lift the page above a recorded one; the recorded pages still hold the first ranks
    out = em.missed_gold({1: 1, 2: 2}, [1, 2], np.array([.3, .8]), [(1, .7)], [2])
    assert out == [{"no": 2, "rank": 2, "sim": .8}]


# --- the check ------------------------------------------------------------------------------------------------------
async def _page(store, tmp_path):
    eval_dir, _ = await _mapped(store, tmp_path)
    return eval_dir, build_showcase(store, eval_dir, "<p>overview</p>")


def _results(html, store, eval_dir):
    return {name: ok for name, ok, _ in em.check(html, store, eval_dir, eval_dir.parent / "rag.db")}


async def test_check_accepts_the_built_page(store, tmp_path):
    eval_dir, html = await _page(store, tmp_path)
    results = _results(html, store, eval_dir)
    assert results["records"] and results["question vectors"] and results["page size"]


@pytest.mark.parametrize("change", ["score", "order", "rerank", "chunk"])
async def test_check_catches_a_page_that_differs_from_the_database(store, tmp_path, change):
    eval_dir, html = await _page(store, tmp_path)
    data = em.page_data(html)
    pages = {e["stage"]: e["pages"] for e in data["cases"][0]["turns"][0]["events"]
             if e["type"] == "retrieval" and e["method"] == "text"}
    if change == "score":
        pages["retrieve"][0]["score"] -= 0.0001
    elif change == "order":
        pages["retrieve"].reverse()
    elif change == "rerank":
        pages["rerank"].reverse()
    else:
        next(iter(data["maps"]["cases"]["1"]["text"]["questions"].values()))["hits"].reverse()
    payload = json.dumps(data).replace("<", "\\u003c")
    broken = re.sub(r'(<script id="showcase-data"[^>]*>).*?(</script>)', lambda m: m[1] + payload + m[2], html, flags=re.S)
    assert not _results(broken, store, eval_dir)["records"]


async def test_check_fails_without_map_data(store, tmp_path):
    eval_dir = await _eval_case(store, tmp_path, FakeGateway())
    html = build_showcase(store, eval_dir, "<p>overview</p>")
    assert not _results(html, store, eval_dir)["records"]
