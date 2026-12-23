"""Per-case FAISS indices. Searches only ever open files under CASES_DIR/<case_id>/ — the isolation guarantee."""
import time
from pathlib import Path

import faiss
import numpy as np

from . import config
from .gateway import Usage, image_data_url
from .store import Store

TEXT_CANDIDATES = 50
EMBED_BATCH = 16


def _dir(case_id: int) -> Path:
    return config.CASES_DIR / str(case_id)


def _write(case_id: int, name: str, vectors: np.ndarray, ids: list[int]) -> None:
    path = _dir(case_id)
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{name}.faiss").unlink(missing_ok=True)
    (path / f"{name}_ids.npy").unlink(missing_ok=True)
    if not ids:
        return
    idx = faiss.IndexFlatIP(vectors.shape[1])
    idx.add(np.ascontiguousarray(vectors, dtype=np.float32))
    faiss.write_index(idx, str(path / f"{name}.faiss"))
    np.save(path / f"{name}_ids.npy", np.asarray(ids, dtype=np.int64))


async def build_case_index(store: Store, gw, case_id: int, on_progress=None, steps: dict | None = None) -> Usage:
    """Embed every chunk and page of the case. `steps` (optional) receives time, tokens and calls per index."""
    usage = Usage()
    chunks = store.list_chunks(case_id)
    pages = store.list_pages(case_id)
    total, done = len(chunks) + len(pages), 0
    text_vecs, t0 = [], time.perf_counter()
    for i in range(0, len(chunks), EMBED_BATCH):
        if on_progress:
            on_progress(f"indexing {done}/{total}")
        done += len(chunks[i:i + EMBED_BATCH])
        vecs, u = await gw.embed_text([c["text"] for c in chunks[i:i + EMBED_BATCH]],
                                      tags={"method": "none", "stage": "index_text", "case": case_id})
        text_vecs.append(vecs)
        usage += u
    # Text index rows are keyed by the chunk's page, so search never needs the store.
    _write(case_id, "text", np.vstack(text_vecs) if text_vecs else np.zeros((0, 1)), [c["page_id"] for c in chunks])
    text_usage, t1 = usage, time.perf_counter()

    image_vecs = []
    for i in range(0, len(pages), EMBED_BATCH):
        if on_progress:
            on_progress(f"indexing {done}/{total}")
        done += len(pages[i:i + EMBED_BATCH])
        items = [[{"type": "image_url", "image_url": {"url": image_data_url(Path(p["image_path"]))}}]
                 for p in pages[i:i + EMBED_BATCH]]
        vecs, u = await gw.embed_multimodal(items, tags={"method": "none", "stage": "index_image", "case": case_id})
        image_vecs.append(vecs)
        usage += u
    _write(case_id, "image", np.vstack(image_vecs) if image_vecs else np.zeros((0, 1)), [p["id"] for p in pages])
    if steps is not None:
        image_usage = Usage(usage.tokens_in - text_usage.tokens_in, 0, usage.calls - text_usage.calls)
        steps.update(text_index_ms=round((t1 - t0) * 1000), image_index_ms=round((time.perf_counter() - t1) * 1000),
                     text_index_tokens=text_usage.tokens_in, image_index_tokens=image_usage.tokens_in,
                     text_index_calls=text_usage.calls, image_index_calls=image_usage.calls)
    return usage


def _search(case_id: int, name: str, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
    path = _dir(case_id) / f"{name}.faiss"
    if not path.exists():
        return []
    idx = faiss.read_index(str(path))
    ids = np.load(_dir(case_id) / f"{name}_ids.npy")
    scores, rows = idx.search(np.asarray(qvec, dtype=np.float32).reshape(1, -1), min(k, idx.ntotal))
    return [(int(ids[r]), float(s)) for r, s in zip(rows[0], scores[0]) if r >= 0]


def search_text(case_id: int, qvec: np.ndarray, n_pages: int) -> list[tuple[int, float]]:
    """Top chunks mapped to their pages, deduplicated keeping each page's best score."""
    seen, out = set(), []
    for page, score in _search(case_id, "text", qvec, TEXT_CANDIDATES):
        if page not in seen:
            seen.add(page)
            out.append((page, score))
    return out[:n_pages]


def search_image(case_id: int, qvec: np.ndarray, n_pages: int) -> list[tuple[int, float]]:
    return _search(case_id, "image", qvec, n_pages)
