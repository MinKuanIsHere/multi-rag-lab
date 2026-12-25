"""Embed the evaluation questions again, for the embedding map (eval.embedding_map). Paid: run it once.

The evaluation stored rankings and similarities, not the question vectors. This sends each round-1 question through the
same request builders as the pipelines, without writing to the database: the image-index query for every question, and the
text-index query (with a regenerated caption when the question has an image) where the document has a text index.

Every paid reply is appended to data/eval/question_vectors.jsonl at once, so a rerun only pays for what is missing. The
token caps cover the whole file, not one run.

Run inside docker: python -m eval.question_vectors [--only ID ...]
"""
import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import faiss
import numpy as np

from rag_api import config
from rag_api.gateway import Gateway
from rag_api.models import model_specs
from rag_api.pipelines import Query, caption_messages, image_query_content, text_query
from rag_api.store import Store

from .annotations import load_annotations

FILE = "question_vectors.jsonl"
CAPS = {"image": 80_000, "text": 25_000}  # tokens, in + out
SIDE = {"image": "image", "caption": "text", "text": "text"}  # paid step -> the cap it counts against
ALIAS = {"image": "img-embed", "caption": "gen", "text": "text-embed"}


class BudgetReached(Exception):
    """Stop before spending more; everything already paid for is saved."""


@dataclass
class Question:
    id: str
    turn_id: int
    case_id: int
    query: Query
    recorded: dict[str, list[tuple[int, float]]]  # index name -> the evaluation's top pages (page id, similarity)
    expected: dict[str, int]  # paid step -> tokens the evaluation spent on it


def load_questions(store: Store, eval_dir: Path) -> list[Question]:
    out = []
    for turn_id, ann in sorted(load_annotations(eval_dir).items()):
        if ann["round"] != 1:
            continue
        turn, recorded, expected = store.get_turn(turn_id), {}, {}
        for e in store.events_after(turn_id, 0):
            if e.get("method") not in ("image", "text"):
                continue
            if e["type"] == "retrieval" and e.get("stage") == "retrieve":
                recorded[e["method"]] = [(p["page_id"], p["score"]) for p in e["pages"]]
            elif e["type"] == "step_end" and e["step"] in ("caption", "embed_query"):
                step = "caption" if e["step"] == "caption" else e["method"]
                expected[step] = e["tokens"]["in"] + e["tokens"]["out"]
        image = Path(turn["query_image_path"]) if turn["query_image_path"] else None
        out.append(Question(ann["id"], turn_id, turn["case_id"], Query(turn["query_text"], image), recorded, expected))
    return out


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def tokens_spent(rows: list[dict], side: str) -> int:
    return sum(r["tokens_in"] + r["tokens_out"] for r in rows if SIDE[r["step"]] == side)


def load_index(case_id: int, name: str) -> tuple[np.ndarray, list[int]] | None:
    """The stored vectors of one index ("text" or "image") and the page id of each row; None if there is no index."""
    path = config.CASES_DIR / str(case_id) / f"{name}.faiss"
    if not path.exists():
        return None
    stored = faiss.read_index(str(path))
    return stored.reconstruct_n(0, stored.ntotal), np.load(path.with_name(f"{name}_ids.npy")).tolist()


def max_difference(q: Question, name: str, vector) -> float:
    """Largest gap between a recorded similarity and the same page's similarity to the new vector (its best chunk)."""
    vectors, page_ids = load_index(q.case_id, name)
    sims, rows = vectors @ np.asarray(vector, dtype=np.float32), np.asarray(page_ids)
    return max(abs(float(sims[rows == page].max()) - score) for page, score in q.recorded[name])


async def collect(gw, questions: list[Question], out: Path, only: list[str] | None = None,
                  caps: dict[str, int] = CAPS) -> None:
    rows = load_rows(out)
    done = {(r["id"], r["step"]): r for r in rows}
    models = {s.alias: s.display for s in model_specs()}

    async def pay(q: Question, step: str, call) -> dict:
        """The saved row of this step; without one, make the call and save its reply before anything else."""
        if (q.id, step) in done:
            return done[q.id, step]
        side = SIDE[step]
        spent = tokens_spent(rows, side)
        if spent >= caps[side] or spent + q.expected.get(step, 0) > caps[side]:
            raise BudgetReached(f"{side} side: {spent} tokens spent; {q.id} {step} would pass the cap of {caps[side]}")
        reply, usage = await call()
        row = {"id": q.id, "turn_id": q.turn_id, "step": step, "model": models[ALIAS[step]],
               "date": date.today().isoformat(), "tokens_in": usage.tokens_in, "tokens_out": usage.tokens_out,
               "calls": usage.calls, **reply}
        with out.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        rows.append(row)
        done[q.id, step] = row
        if not usage.tokens_in:
            raise BudgetReached(f"{q.id} {step}: the reply has no token usage, so the cap cannot be checked")
        return row

    async def image_vector(q: Question) -> list[float]:
        async def call():
            vecs, usage = await gw.embed_multimodal([image_query_content(q.query)],
                                                    tags={"method": "image", "stage": "embed_query", "case": q.case_id})
            return {"vector": vecs[0].tolist()}, usage
        return (await pay(q, "image", call))["vector"]

    async def text_vector(q: Question) -> list[float]:
        async def describe():
            text, usage = await gw.chat(caption_messages(q.query.image_path), alias="gen",
                                        tags={"method": "text", "stage": "caption", "case": q.case_id})
            return {"caption": text.strip()}, usage

        async def embed():
            vecs, usage = await gw.embed_text([text_query(q.query, caption)],
                                              tags={"method": "text", "stage": "embed_query", "case": q.case_id})
            return {"vector": vecs[0].tolist()}, usage
        caption = (await pay(q, "caption", describe))["caption"] if q.query.image_path else ""
        return (await pay(q, "text", embed))["vector"]

    for q in questions:
        if only and q.id not in only:
            continue
        diffs = {"image": max_difference(q, "image", await image_vector(q))}
        if "text" in q.recorded:  # else the document has no text layer, so there is no text index to search
            diffs["text"] = max_difference(q, "text", await text_vector(q))
        print(f"{q.id}: largest difference from the recorded similarities "
              f"{', '.join(f'{name} {d:.4f}' for name, d in diffs.items())}"
              f" | tokens so far: image {tokens_spent(rows, 'image')}, text {tokens_spent(rows, 'text')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", metavar="ID", help="only these question ids")
    args = parser.parse_args()
    eval_dir = config.DATA_DIR / "eval"
    questions, stopped = load_questions(Store(config.DB_PATH), eval_dir), None
    try:
        asyncio.run(collect(Gateway.default(), questions, eval_dir / FILE, args.only))
    except BudgetReached as e:
        stopped = e
    rows = load_rows(eval_dir / FILE)
    print(f"{sum(r['calls'] for r in rows)} calls saved: image side {tokens_spent(rows, 'image')} tokens, "
          f"text side {tokens_spent(rows, 'text')} tokens")
    if stopped:
        raise SystemExit(f"stopped: {stopped}")


if __name__ == "__main__":
    main()
