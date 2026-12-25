"""2D map of each evaluation case's vector store, with its questions placed on it (the "Embedding map" tab). Free.

Dots are the stored vectors (a chunk in the text index, a page in the image index) laid out by t-SNE; the two indexes are
different vector spaces and get separate maps. A star is a question vector from eval.question_vectors, placed where the dots
around it best match the dots most similar to it (see `place`). Retrieval ranks and similarities are not copied here: the page reads them from the
recorded events, and this file adds what the evaluation did not record.

Run inside docker: python -m eval.embedding_map            -> data/eval/embedding_map.json
                   python -m eval.embedding_map --check    -> checks docs/index.html against the database (exit code 1 on failure)
"""
import argparse
import json
import re
import sqlite3
from pathlib import Path

import numpy as np

from rag_api import config
from rag_api.store import Store

from .annotations import load_annotations
from .question_vectors import FILE as VECTORS_FILE
from .question_vectors import Question, load_index, load_questions, load_rows, max_difference

FILE = "embedding_map.json"
PAGE = Path("docs/index.html")
SEED = 0
PERPLEXITY = 12
STAR_PERPLEXITY = 5
GRID, CLEARANCE = 121, 0.035 # candidate star positions per axis; how far a star stays from any dot (share of the map)
NEIGHBOURS = 5
OPENING_CHARS = 70
MAX_VECTOR_DIFF, MIN_IMAGE_SHARE, MIN_ACCURACY, MAX_PAGE_BYTES = 0.01, 0.95, 0.56, 12_000_000


# --- layout ---------------------------------------------------------------------------------------------------------
# t-SNE amplifies the last bit of its input, and matrix products differ in it from one thread count to another. Rounding the
# products and using einsum (never threaded) inside the loop keeps the map the same on every run.
def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.astype(np.float64) @ b.astype(np.float64).T).round(9)


def _distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared distances between unit vectors."""
    return np.maximum(2 - 2 * _dot(a, b), 0)


def _weights(d: np.ndarray, perplexity: float) -> np.ndarray:
    """Gaussian neighbour weights over distances `d`, with the width that gives the requested perplexity."""
    d, target = d - d.min(), np.log(perplexity)
    low, high, beta = 0.0, np.inf, 1.0
    for _ in range(60):
        p = np.exp(-d * beta)
        total = p.sum()
        entropy = np.log(total) + beta * (d * p).sum() / total
        if abs(entropy - target) < 1e-5:
            break
        if entropy > target:
            low, beta = beta, beta * 2 if high == np.inf else (beta + high) / 2
        else:
            high, beta = beta, (beta + low) / 2
    return p / total


def pca(x: np.ndarray) -> np.ndarray:
    centred = x.astype(np.float64) - x.mean(0)
    axes = np.linalg.svd(centred, full_matrices=False)[2][:2]
    axes *= np.sign(axes[np.arange(len(axes)), np.abs(axes).argmax(1)])[:, None]  # SVD leaves the sign open
    y = _dot(centred, axes)
    return np.pad(y, ((0, 0), (0, 2 - y.shape[1])))


def tsne(x: np.ndarray, seed: int = SEED, steps: int = 600, exaggerated: int = 150) -> np.ndarray:
    n = len(x)
    d, p = _distances(x, x), np.zeros((n, n))
    for i in range(n):
        others = np.arange(n) != i
        p[i, others] = _weights(d[i, others], min(PERPLEXITY, (n - 1) / 3))
    p = np.maximum((p + p.T) / (2 * n), 1e-12)
    y = pca(x)
    # the seeded noise separates identical vectors, which no gradient would
    y = 1e-2 * y / y.std() + 1e-4 * np.random.default_rng(seed).normal(size=y.shape)
    velocity, gain, rate = np.zeros_like(y), np.ones_like(y), max(n / 12, 10)
    for step in range(steps):
        early = step < exaggerated
        kernel = 1 / (1 + ((y[:, None] - y[None]) ** 2).sum(-1))
        np.fill_diagonal(kernel, 0)
        pull = ((12 if early else 1) * p - np.maximum(kernel / kernel.sum(), 1e-12)) * kernel
        gradient = 4 * (pull.sum(1)[:, None] * y - np.einsum("ij,jk->ik", pull, y))
        gain = np.where(np.sign(gradient) != np.sign(velocity), gain + 0.2, gain * 0.8).clip(0.01)
        velocity = (0.5 if early else 0.8) * velocity - rate * gain * gradient
        y = y + velocity
        y -= y.mean(0)
    return y


def layout(x: np.ndarray) -> np.ndarray:
    return tsne(x) if len(x) >= 8 else pca(x)  # t-SNE needs a neighbourhood; a handful of dots has none


def place(x: np.ndarray, y: np.ndarray, questions: np.ndarray) -> np.ndarray:
    """Where questions go among the fixed dots: the grid point whose nearest dots include most of the most similar ones.

    Ties go to the best t-SNE fit. That fit alone keeps the rank-1 dot closest more often but shares fewer neighbours (text
    index 49% instead of 60%), and which dots surround a star is what a reader takes from the map.
    """
    low, high = y.min(0), y.max(0)
    grid = np.stack(np.meshgrid(*np.linspace(low, high, GRID).T), -1).reshape(-1, 2)
    d = ((grid[:, None] - y[None]) ** 2).sum(-1)
    clear = d.min(1) >= (CLEARANCE * (high - low).max()) ** 2
    grid, d = grid[clear], d[clear]
    nearest = np.argsort(d, axis=1, kind="stable")[:, :NEIGHBOURS]
    kernel = 1 / (1 + d)
    fit = np.log(kernel / kernel.sum(1, keepdims=True))
    stars = []
    for question in questions:
        top = np.argsort(-_dot(x, question[None])[:, 0], kind="stable")[:NEIGHBOURS]
        shared = np.isin(nearest, top).sum(1)
        weights = _weights(_distances(question[None], x)[0], min(STAR_PERPLEXITY, max(len(x) / 2, 1)))
        stars.append(grid[np.lexsort((-_dot(fit, weights[None])[:, 0], -shared))[0]])
    return np.array(stars)


def to_unit_square(points: np.ndarray) -> np.ndarray:
    """Fit into [0, 1] with one scale for both axes, so distances on screen are the distances that were measured."""
    low, high = points.min(0), points.max(0)
    return 0.5 + (points - (low + high) / 2) / max((high - low).max(), 1e-9)


def shared_neighbours(dots: np.ndarray, star: np.ndarray, sims: np.ndarray) -> int:
    """How many of the dots nearest to the star are also its most similar ones."""
    nearest = np.argsort(((dots - star) ** 2).sum(1), kind="stable")[:NEIGHBOURS]
    return len(set(nearest.tolist()) & set(np.argsort(-sims, kind="stable")[:NEIGHBOURS].tolist()))


# --- the data file --------------------------------------------------------------------------------------------------
def best_rows(page_ids: list[int], sims: np.ndarray, pages: list[int]) -> list[int]:
    """For each page, the index row most similar to the question."""
    return [max((i for i, p in enumerate(page_ids) if p == page), key=lambda i: sims[i]) for page in pages]


def missed_gold(page_nos: dict[int, int], page_ids: list[int], sims: np.ndarray, recorded: list[tuple[int, float]],
                gold: list[int]) -> list[dict]:
    """Rank and similarity of each gold page outside the recorded top pages, which keep the first ranks."""
    top = {page for page, _ in recorded}
    best = {page: float(sims[row]) for page, row in
            zip(dict.fromkeys(page_ids), best_rows(page_ids, sims, list(dict.fromkeys(page_ids))))}
    rest = sorted((page for page in best if page not in top), key=lambda page: -best[page])
    out = []
    for page, no in page_nos.items():
        if no in gold and page not in top:
            found = page in best  # a page without text has no chunk in the text index
            out.append({"no": no, "rank": len(top) + 1 + rest.index(page) if found else None,
                        "sim": round(best[page], 4) if found else None})
    return out


def _index_map(name: str, questions: list[Question], vectors: dict, gold: dict[int, list[int]], page_nos: dict[int, int],
               chunks: list[dict]) -> dict | None:
    stored = load_index(questions[0].case_id, name)
    if stored is None:
        return None
    x, page_ids = stored
    if name == "text" and [c["page_id"] for c in chunks] != page_ids:
        raise SystemExit(f"case {questions[0].case_id}: the text index does not match the chunks in the database")
    y = layout(x)
    queries = np.array([vectors[q.id, name]["vector"] for q in questions], dtype=np.float32)
    points = to_unit_square(np.vstack([y, place(x, y, queries)])).round(4)
    dots, stars = points[:len(x)], points[len(x):]
    out = {"dots": [{"x": at[0], "y": at[1], "page": page, "no": page_nos[page]} for at, page in zip(dots.tolist(), page_ids)],
           "questions": {}}
    if name == "text":
        for dot, chunk in zip(out["dots"], chunks):
            dot["text"] = " ".join(chunk["text"].split())[:OPENING_CHARS]
    for q, star, vector in zip(questions, stars, queries):
        sims = _dot(x, vector[None])[:, 0].round(4)
        entry = {"xy": star.tolist(), "sims": [round(s, 4) for s in sims.tolist()],
                 "hits": best_rows(page_ids, sims, [page for page, _ in q.recorded[name]]),
                 "near": shared_neighbours(dots, star, sims),
                 "missed": missed_gold(page_nos, page_ids, sims, q.recorded[name], gold[q.turn_id])}
        if name == "text" and q.query.image_path:
            entry["caption"] = vectors[q.id, "caption"]["caption"]
        out["questions"][str(q.turn_id)] = entry
    return out


def accuracy(cases: dict[str, dict], name: str) -> dict:
    """Mean share of a star's nearest dots that are its most similar ones, where an index has more than that many dots."""
    near = [q["near"] for case in cases.values() if case[name] and len(case[name]["dots"]) > NEIGHBOURS
            for q in case[name]["questions"].values()]
    return {"share": round(sum(near) / (NEIGHBOURS * len(near)), 4) if near else None, "questions": len(near)}


def _missing(questions: list[Question], vectors: dict) -> list[str]:
    return [q.id for q in questions if any((q.id, name) not in vectors for name in q.recorded)]


def _vectors(eval_dir: Path) -> dict[tuple[str, str], dict]:
    return {(r["id"], r["step"]): r for r in load_rows(eval_dir / VECTORS_FILE)}


def build(store: Store, eval_dir: Path) -> dict:
    questions, vectors, cases = load_questions(store, eval_dir), _vectors(eval_dir), {}
    if missing := _missing(questions, vectors):
        raise SystemExit(f"no vector yet for {', '.join(missing)}: run eval.question_vectors first")
    gold = {turn_id: ann["gold_pages"] for turn_id, ann in load_annotations(eval_dir).items()}
    for case_id in sorted({q.case_id for q in questions}):
        mine = [q for q in questions if q.case_id == case_id]
        page_nos, chunks = {p["id"]: p["page_no"] for p in store.list_pages(case_id)}, store.list_chunks(case_id)
        cases[str(case_id)] = {name: _index_map(name, mine, vectors, gold, page_nos, chunks) for name in ("text", "image")}
    models = {step: next((r["model"] for (_, s), r in vectors.items() if s == step), None) for step in ("text", "image")}
    return {"models": models, "accuracy": {name: accuracy(cases, name) for name in ("text", "image")}, "cases": cases}


# --- the check ------------------------------------------------------------------------------------------------------
def page_data(html: str) -> dict:
    return json.loads(re.search(r'<script id="showcase-data" type="application/json">(.*?)</script>', html, re.S).group(1))


def _check_records(data: dict, questions: list[Question], db_path: Path) -> tuple[bool, str]:
    """The page's ranks, similarities, rerank order and marked chunks against the events table, read directly."""
    turns = {t["turn"]["id"]: t for c in data["cases"] for t in c["turns"]}
    maps, wrong, count = (data.get("maps") or {}).get("cases", {}), [], {"image": 0, "text": 0}
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    stages = lambda events, name: {e["stage"]: [(p["page_id"], p["page_no"], p["score"]) for p in e["pages"]]  # noqa: E731
                                   for e in events if e["type"] == "retrieval" and e["method"] == name}
    for q in questions:
        events = [json.loads(js) for (js,) in db.execute("SELECT json FROM events WHERE turn_id=? ORDER BY seq", (q.turn_id,))]
        for name in count:
            truth = stages(events, name)
            shown = stages(turns[q.turn_id]["events"], name) if q.turn_id in turns else {}
            index = (maps.get(str(q.case_id)) or {}).get(name)
            if not truth:
                if index:
                    wrong.append(f"{q.id} {name}: a map without a record")
                continue
            count[name] += 1
            entry = index and index["questions"].get(str(q.turn_id))
            if any(shown.get(stage) != truth[stage] for stage in ("retrieve", "rerank")) or not entry:
                wrong.append(f"{q.id} {name}")
                continue
            for (page, _, _), row in zip(truth["retrieve"], entry["hits"], strict=True):
                own = [s for dot, s in zip(index["dots"], entry["sims"]) if dot["page"] == page]
                if index["dots"][row]["page"] != page or entry["sims"][row] != max(own):
                    wrong.append(f"{q.id} {name}: marks the wrong dot for page id {page}")
    db.close()
    return not wrong, f"image {count['image']} questions, text {count['text']} questions; differences: {wrong or 'none'}"


def _check_vectors(questions: list[Question], vectors: dict) -> tuple[bool, str]:
    if _missing(questions, vectors):
        return False, "question vectors are missing"
    diffs = {name: {q.id: max_difference(q, name, vectors[q.id, name]["vector"]) for q in questions if name in q.recorded}
             for name in ("image", "text")}
    with_image = {q.id for q in questions if q.query.image_path}
    close = lambda values: sum(d <= MAX_VECTOR_DIFF for d in values)  # noqa: E731
    plain = [d for qid, d in diffs["text"].items() if qid not in with_image]
    captioned = {qid: round(d, 4) for qid, d in diffs["text"].items() if qid in with_image}
    ok = close(diffs["image"].values()) >= MIN_IMAGE_SHARE * len(diffs["image"]) and close(plain) == len(plain)
    return ok, (f"within {MAX_VECTOR_DIFF} of the record: image {close(diffs['image'].values())}/{len(diffs['image'])} "
                f"(largest {max(diffs['image'].values()):.4f}), text without an image {close(plain)}/{len(plain)} "
                f"(largest {max(plain, default=0):.4f}); with a regenerated caption (listed only): {captioned}")


def _check_accuracy(data: dict) -> tuple[bool, str]:
    """Recomputed from the coordinates and similarities in the page, and compared with the numbers it states."""
    maps, ok, detail = data.get("maps") or {"cases": {}}, True, []
    for name in ("image", "text"):
        for index in (case[name] for case in maps["cases"].values() if case[name]):
            dots = np.array([[d["x"], d["y"]] for d in index["dots"]])
            for q in index["questions"].values():
                ok &= q["near"] == shared_neighbours(dots, np.array(q["xy"]), np.array(q["sims"]))
        found = accuracy(maps["cases"], name)
        ok &= found["share"] is not None and found["share"] >= MIN_ACCURACY and found == maps["accuracy"][name]
        detail.append(f"{name} {found['share']} over {found['questions']} questions")
    return bool(ok), f"{', '.join(detail)}; needs {MIN_ACCURACY}"


def check(html: str, store: Store, eval_dir: Path, db_path: Path) -> list[tuple[str, bool, str]]:
    data, questions = page_data(html), load_questions(store, eval_dir)
    size = len(html.encode())
    return [("records", *_check_records(data, questions, db_path)),
            ("question vectors", *_check_vectors(questions, _vectors(eval_dir))),
            ("2D accuracy", *_check_accuracy(data)),
            ("page size", size <= MAX_PAGE_BYTES, f"{size} bytes, limit {MAX_PAGE_BYTES}")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help=f"check {PAGE} instead of building the data")
    eval_dir, store = config.DATA_DIR / "eval", Store(config.DB_PATH)
    if parser.parse_args().check:
        results = check(PAGE.read_text(), store, eval_dir, config.DB_PATH)
        for name, ok, detail in results:
            print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        raise SystemExit(0 if all(ok for _, ok, _ in results) else 1)
    data = build(store, eval_dir)
    (eval_dir / FILE).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {eval_dir / FILE}: {len(data['cases'])} cases, 2D accuracy {data['accuracy']}")


if __name__ == "__main__":
    main()
