"""Measure offline (ingest) cost per document and step: rendering, text extraction, text index, image index.

Each goldset PDF is uploaded into a temporary case through the same HTTP API as the UI; its recorded steps are kept and
the case is deleted, so the evaluation cases (and the page ids their stored answers point at) stay untouched.

Run inside docker: python -m eval.measure_ingest --base http://rag-api:8000   (spends embedding API calls)
Writes data/eval/ingest.json: {doc: {"ms", "pages", "steps": {...}}}.
"""
import argparse
import asyncio
import json
from pathlib import Path

import httpx

from .run_eval import OUT, TIMEOUT, upload_and_wait


async def measure(client: httpx.AsyncClient, pdfs: list[Path]) -> dict[str, dict]:
    out = {}
    for n, pdf in enumerate(pdfs, 1):
        case_id = (await client.post("/cases", json={"title": f"ingest_{n:02d}", "source": "eval"})).json()["id"]
        try:
            row = await upload_and_wait(client, case_id, pdf)
            if row["status"] != "ready":
                raise RuntimeError(f"ingest of {pdf.name} failed: {row['error']}")
            out[pdf.name] = {"ms": row["ingest_ms"], "pages": row["pages"], "steps": json.loads(row["ingest_steps"])}
            print(f"{pdf.name}: {row['pages']} pages, {out[pdf.name]}", flush=True)
        finally:
            await client.delete(f"/cases/{case_id}")
    return out


async def main(base: str) -> None:
    docs = list(dict.fromkeys(json.loads(line)["doc_id"] for line in (OUT / "goldset.jsonl").read_text().splitlines()))
    async with httpx.AsyncClient(base_url=base, timeout=TIMEOUT) as client:
        out = await measure(client, [OUT / "docs" / d for d in docs])
    (OUT / "ingest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"wrote {OUT / 'ingest.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://rag-api:8000")
    asyncio.run(main(parser.parse_args().base))
