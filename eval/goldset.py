"""Build the ~10-item goldset (spec §7): MMLongBench-Doc text questions + image queries cut from their evidence pages.

Run inside docker: python -m eval.goldset
Data: MMLongBench-Doc (CC BY-NC 4.0) — downloaded into data/eval/, never committed.
"""
import ast
import json
import re
import shutil
import subprocess
import tempfile
import urllib.request
from itertools import chain, zip_longest
from pathlib import Path

from PIL import Image, ImageStat

OUT = Path("data/eval")
SAMPLES_URL = "https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/main/data/samples.json"
DOC_URLS = ("https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/resolve/main/documents/{}",
            "https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/main/data/documents/{}")
VISUAL = {"Chart", "Table", "Figure"}
PURE = "Pure-text (Plain-text)"
N_DOCS, N_VISUAL_TEXT, N_PURE_TEXT, N_IMAGE, N_TEXT_IMAGE = 3, 2, 2, 3, 3
MIN_SIDE = 200
MIN_STDDEV = 20
MAX_DOWNLOADS = 25


def _candidates(samples: list[dict]) -> list[dict]:
    """Answerable, single-evidence-page questions, with parsed fields."""
    out = []
    for s in samples:
        pages = ast.literal_eval(s["evidence_pages"] or "[]")
        if s["answer"] == "Not answerable" or len(pages) != 1:
            continue
        sources = set(ast.literal_eval(s["evidence_sources"] or "[]"))
        out.append({"doc_id": s["doc_id"], "question": s["question"], "answer": s["answer"],
                    "answer_format": s["answer_format"], "gold_pages": pages, "evidence_sources": sorted(sources),
                    "visual": bool(sources & VISUAL), "pure": PURE in sources})
    return out


def _round_robin(groups: list[list[dict]], n: int) -> list[dict]:
    return [x for x in chain.from_iterable(zip_longest(*groups)) if x is not None][:n]


def choose_docs(samples: list[dict], page_counts: dict[str, int], max_pages: int = 20) -> list[str]:
    cands = [c for c in _candidates(samples) if page_counts.get(c["doc_id"], 10**9) <= max_pages]
    stats: dict[str, list[int]] = {}
    for c in cands:
        stats.setdefault(c["doc_id"], [0, 0])
        stats[c["doc_id"]][0] += c["visual"]
        stats[c["doc_id"]][1] += 1
    return sorted(stats, key=lambda d: (-stats[d][0], -stats[d][1], d))[:N_DOCS]


def select(samples: list[dict], page_counts: dict[str, int], max_pages: int = 20) -> list[dict]:
    """Spec §7.2: the 4 text questions (2 with Figure/Chart/Table evidence, 2 pure-text) from 3 short documents."""
    docs = choose_docs(samples, page_counts, max_pages)
    cands = [c for c in _candidates(samples) if c["doc_id"] in docs]
    by_doc = lambda pred: [[c for c in cands if c["doc_id"] == d and pred(c)] for d in docs]
    visual = _round_robin(by_doc(lambda c: c["visual"]), N_VISUAL_TEXT)
    pure = _round_robin(by_doc(lambda c: c["pure"] and not c["visual"]), N_PURE_TEXT)
    return [{**c, "input_type": "text", "source": "mmlongbench"} for c in visual + pure]


def extract_query_image(pdf: Path, page_no: int, out: Path) -> bool:
    """Largest embedded image on the page with both sides >= MIN_SIDE, saved as PNG."""
    page_args = ["-f", str(page_no), "-l", str(page_no)]
    listing = subprocess.run(["pdfimages", "-list", *page_args, str(pdf)], capture_output=True, text=True,
                             check=True).stdout.splitlines()[2:]
    # Columns: page num type ...; soft masks / stencils are listed as their own "images" but are not pictures.
    pictures = {int(cols[1]) for cols in (line.split() for line in listing) if len(cols) > 2 and cols[2] == "image"}
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdfimages", "-png", *page_args, str(pdf), f"{d}/img"], capture_output=True, check=True)
        best, best_area = None, 0
        for path in Path(d).glob("img-*.png"):
            if int(path.stem.split("-")[1]) not in pictures:
                continue
            img = Image.open(path)
            w, h = img.size
            # Near-uniform images (soft masks, blank fills) carry nothing to search with.
            if ImageStat.Stat(img.convert("L")).stddev[0] < MIN_STDDEV:
                continue
            if min(w, h) >= MIN_SIDE and w * h > best_area:
                best, best_area = path, w * h
        if best is None:
            return False
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.open(best).convert("RGB").save(out, "PNG")
        return True


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def _download_doc(doc_id: str) -> Path:
    dest = OUT / "docs" / doc_id
    if not dest.exists():
        for template in DOC_URLS:
            try:
                _download(template.format(urllib.request.quote(doc_id)), dest)
                break
            except Exception as e:
                print(f"  download failed from {template.split('/')[2]}: {e}")
        else:
            raise RuntimeError(f"cannot download {doc_id}")
    return dest


def _page_count(pdf: Path) -> int:
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"^Pages:\s+(\d+)", out, re.M).group(1))


def main() -> None:
    samples_path = OUT / "samples.json"
    if not samples_path.exists():
        _download(SAMPLES_URL, samples_path)
    samples = json.loads(samples_path.read_text())
    cands = _candidates(samples)
    visual_per_doc: dict[str, int] = {}
    for c in cands:
        visual_per_doc[c["doc_id"]] = visual_per_doc.get(c["doc_id"], 0) + c["visual"]
    ranked_docs = sorted((d for d, n in visual_per_doc.items() if n), key=lambda d: -visual_per_doc[d])

    page_counts: dict[str, int] = {}
    for max_pages in (20, 40):
        for doc in ranked_docs[:MAX_DOWNLOADS]:
            if sum(1 for n in page_counts.values() if n <= max_pages) >= N_DOCS * 2:
                break
            if doc not in page_counts:
                page_counts[doc] = _page_count(_download_doc(doc))
                print(f"  {doc}: {page_counts[doc]} pages")
        text_rows = select(samples, page_counts, max_pages)
        if len(text_rows) == N_VISUAL_TEXT + N_PURE_TEXT:
            break
    else:
        raise RuntimeError("not enough qualifying documents")
    docs = choose_docs(samples, page_counts, max_pages)
    print(f"documents (<= {max_pages} pages): {docs}")

    used = {(r["doc_id"], r["question"]) for r in text_rows}
    image_cands = [c for c in cands if c["doc_id"] in docs and c["visual"] and (c["doc_id"], c["question"]) not in used]
    rows, n, used_pages = [], 0, set()
    for c in image_cands:
        if len([r for r in rows if r["input_type"] == "image"]) == N_IMAGE and \
           len([r for r in rows if r["input_type"] == "text+image"]) == N_TEXT_IMAGE:
            break
        page_key = (c["doc_id"], c["gold_pages"][0])
        if page_key in used_pages:  # one query image per evidence page, or two rows would test the same thing
            continue
        n += 1
        query_image = Path("queries") / f"q{n:02d}.png"
        if not extract_query_image(OUT / "docs" / c["doc_id"], c["gold_pages"][0], OUT / query_image):
            continue
        used_pages.add(page_key)
        kind = "text+image" if len([r for r in rows if r["input_type"] == "text+image"]) < N_TEXT_IMAGE else "image"
        row = {**c, "input_type": kind, "query_image": str(query_image), "source": "generated"}
        if kind == "image":
            row.update(question=None, answer=None, answer_format=None)
        rows.append(row)

    goldset = text_rows + rows
    with open(OUT / "goldset.jsonl", "w") as f:
        for i, r in enumerate(goldset, 1):
            r.pop("pure", None)
            f.write(json.dumps({"id": f"g{i:02d}", **r}, ensure_ascii=False) + "\n")
    counts = {k: sum(r["input_type"] == k for r in goldset) for k in ("text", "image", "text+image")}
    print(f"wrote {OUT / 'goldset.jsonl'}: {counts}")


if __name__ == "__main__":
    main()
