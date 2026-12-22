"""Drive rag_api over HTTP exactly like the UI does, then score answers (spec §6.3).

Run inside docker: python -m eval.run_eval --base http://rag-api:8000 --rounds 3
Writes data/eval/results.jsonl and data/eval/ingest.json.
"""
import argparse
import asyncio
import json
import re
from pathlib import Path

import httpx

from rag_api.gateway import Gateway
from rag_api.pagerefs import page_refs

from .mmlb_score import eval_score, extract_answer

OUT = Path("data/eval")
TIMEOUT = httpx.Timeout(600.0)


async def upload_and_wait(client: httpx.AsyncClient, case_id: int, pdf: Path, poll_s: float = 0.5) -> dict:
    """Upload a PDF (accepted with 202) and wait until its background ingest is ready or failed; returns the file row."""
    resp = await client.post(f"/cases/{case_id}/files", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
    resp.raise_for_status()
    file_id = resp.json()["file_id"]
    while True:
        row = next(f for f in (await client.get(f"/cases/{case_id}/files")).json() if f["id"] == file_id)
        if row["status"] != "ingesting":
            return row
        await asyncio.sleep(poll_s)


async def _ask(client: httpx.AsyncClient, case_id: int, row: dict) -> tuple[int, list[dict]]:
    data = {"text": row["question"]} if row.get("question") else {}
    files = {}
    if row.get("query_image"):
        files["image"] = ("query.png", (OUT / row["query_image"]).read_bytes(), "image/png")
    resp = await client.post(f"/cases/{case_id}/turns", data=data, files=files or None)
    resp.raise_for_status()
    turn_id = resp.json()["turn_id"]
    events = []
    async with client.stream("GET", f"/turns/{turn_id}/events") as stream:
        async for line in stream.aiter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
                if sum(e["type"] == "done" for e in events) == 3:
                    break
    return turn_id, events


def image_page_pred(answer: str) -> str:
    """The page number an image-only answer gives first. These are our own questions (not MMLongBench), so no judge:
    the judge kept the description after the number and the integer rule then scored every answer 0."""
    refs = page_refs(answer)
    return str(refs[0]) if refs else "Not answerable"


def rescore_image_only(rows: list[dict], gold: dict) -> list[dict]:
    """Re-score round-1 image-only rows from their stored answers (no model calls)."""
    out = []
    for r in rows:
        g = gold.get(r["id"])
        if r["round"] == 1 and g and g["input_type"] == "image" and not r.get("error"):
            pred = image_page_pred(r["answer"])
            r = {**r, "pred": pred, "score": eval_score(g["answer"], pred, g["answer_format"])}
        out.append(r)
    return out


def case_title(n: int, doc_id: str) -> str:
    return f"case_{n:02d}_{re.sub(r'[^a-z0-9]+', '-', Path(doc_id).stem.lower()).strip('-')[:24]}"


def _summarise(events: list[dict], method: str) -> dict:
    mine = [e for e in events if e["method"] == method]
    stages = {e.get("stage", "retrieve"): e for e in mine if e["type"] == "retrieval"}
    final = stages.get("rerank") or (list(stages.values())[-1] if stages else {"pages": []})
    page_ref = stages.get("page_ref", {"pages": [], "refs": []})
    done = next(e for e in mine if e["type"] == "done")
    error = next((e["message"] for e in mine if e["type"] == "error"), None)
    return {"ranked_page_nos": [p["page_no"] for p in final["pages"]],
            "stage_rankings": {s: [p["page_no"] for p in e["pages"]] for s, e in stages.items()},
            # referenced pages are prepended, so they lead the page_ref stage
            "page_refs": [p["page_no"] for p in page_ref["pages"][:len(page_ref.get("refs", []))]],
            "rerank_fallback": any(e["type"] == "rerank_fallback" for e in mine),
            "answer": "".join(e["delta"] for e in mine if e["type"] == "token"),
            "step_ms": {e["step"]: e["ms"] for e in mine if e["type"] == "step_end"},
            "total_ms": done["total_ms"], "tokens_in": done["tokens"]["in"], "tokens_out": done["tokens"]["out"],
            "llm_calls": done["llm_calls"], "error": error}


async def main(base: str, rounds: int) -> None:
    gold = [json.loads(line) for line in (OUT / "goldset.jsonl").read_text().splitlines()]
    docs = list(dict.fromkeys(r["doc_id"] for r in gold))
    gw = Gateway.default()
    results, ingest_ms, cases = [], {}, {}
    async with httpx.AsyncClient(base_url=base, timeout=TIMEOUT) as client:
        for n, doc in enumerate(docs, 1):
            case_id = (await client.post("/cases", json={"title": case_title(n, doc), "source": "eval"})).json()["id"]
            row = await upload_and_wait(client, case_id, OUT / "docs" / doc)
            if row["status"] != "ready":
                raise RuntimeError(f"ingest of {doc} failed: {row['error']}")
            cases[doc], ingest_ms[doc] = case_id, row["ingest_ms"]
            print(f"case {case_id}: {doc} ({row['pages']} pages, {row['ingest_ms']} ms)", flush=True)

        for rnd in range(1, rounds + 1):
            for row in gold:
                turn_id, events = await _ask(client, cases[row["doc_id"]], row)
                for method in ("text", "image", "mix"):
                    r = {"round": rnd, "id": row["id"], "input_type": row["input_type"], "method": method,
                         "pair": row.get("pair"), "case_id": cases[row["doc_id"]], "turn_id": turn_id,
                         **_summarise(events, method), "score": None}
                    if rnd == 1 and row.get("answer") is not None and not r["error"]:
                        pred = (image_page_pred(r["answer"]) if row["input_type"] == "image"
                                else await extract_answer(gw, row["question"], r["answer"]))
                        r["pred"], r["score"] = pred, eval_score(row["answer"], pred, row["answer_format"])
                    results.append(r)
                hits = {m: next(x for x in results[-3:] if x["method"] == m)["ranked_page_nos"][:3] for m in ("text", "image", "mix")}
                print(f"round {rnd} {row['id']} gold {row['gold_pages']} top3 {hits}", flush=True)
                # after every question, so a crash late in a long paid run keeps what was already measured
                (OUT / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    (OUT / "ingest.json").write_text(json.dumps(ingest_ms, ensure_ascii=False))
    print(f"wrote {len(results)} results to {OUT / 'results.jsonl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://rag-api:8000")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--rescore-image-only", action="store_true", help="re-score stored results, no model calls")
    args = parser.parse_args()
    if args.rescore_image_only:
        gold = {g["id"]: g for g in map(json.loads, (OUT / "goldset.jsonl").read_text().splitlines())}
        rows = rescore_image_only([json.loads(line) for line in (OUT / "results.jsonl").read_text().splitlines()], gold)
        (OUT / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"re-scored image-only rows in {OUT / 'results.jsonl'}")
    else:
        asyncio.run(main(args.base, args.rounds))
