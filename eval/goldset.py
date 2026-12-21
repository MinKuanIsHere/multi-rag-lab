"""Build the 100-question goldset (v4 spec, Evaluation): 10 MMLongBench-Doc documents x 10 questions.

Per document: 4 text questions (3 with Chart/Figure/Table evidence + 1 pure-text), the same 3 visual questions again
with their evidence page's image attached (text+image, paired by `pair`), and 3 image-only queries cut from other
pages, whose reference answer is the page number.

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
from pathlib import Path

from PIL import Image, ImageStat

OUT = Path("data/eval")
SAMPLES_URL = "https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/main/data/samples.json"
DOC_URLS = ("https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/resolve/main/documents/{}",
            "https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/main/data/documents/{}")
VISUAL = {"Chart", "Table", "Figure"}
PURE = "Pure-text (Plain-text)"
N_DOCS, N_PAIRS, N_IMAGE = 10, 3, 3
MAX_PAGES = 60  # the platform's limit
MAX_DOWNLOADS = 60
MIN_SIDE = 200
MIN_STDDEV = 20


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


def build_doc_questions(doc_id: str, cands: list[dict], image_pages: list[int], extract) -> list[dict] | None:
    """The 10 rows for one document, or None if it does not qualify.

    `cands`: this document's candidates; `image_pages`: pages with an embedded picture, in page order;
    `extract(page_no, rel_path) -> bool` saves that page's query image (False when nothing usable)."""
    stem = re.sub(r"[^a-z0-9]+", "-", Path(doc_id).stem.lower())[:30]
    image_path = lambda page: f"queries/{stem}-p{page}.png"  # noqa: E731
    paired, used_pages = [], set()
    for c in (c for c in cands if c["visual"]):
        page = c["gold_pages"][0]
        if len(paired) == N_PAIRS:
            break
        if page in image_pages and page not in used_pages and extract(page, image_path(page)):
            paired.append(c)
            used_pages.add(page)
    if len(paired) < N_PAIRS:
        return None
    rest = [c for c in cands if c not in paired]
    fourth = next((c for c in rest if c["pure"] and not c["visual"]), None) or next((c for c in rest if c["visual"]), None)
    if fourth is None:
        return None
    image_only = []
    for page in image_pages:
        if len(image_only) == N_IMAGE:
            break
        if page not in used_pages and extract(page, image_path(page)):
            image_only.append(page)
            used_pages.add(page)
    if len(image_only) < N_IMAGE:
        return None

    def row(c, **kw):
        return {k: v for k, v in {**c, "source": "mmlongbench", **kw}.items() if k != "pure"}

    pairs = [f"p{i}" for i in range(1, N_PAIRS + 1)]
    return ([row(c, input_type="text", pair=p) for c, p in zip(paired, pairs)] +
            [row(fourth, input_type="text", pair=None)] +
            [row(c, input_type="text+image", pair=p, query_image=image_path(c["gold_pages"][0]), source="generated")
             for c, p in zip(paired, pairs)] +
            [{"doc_id": doc_id, "question": None, "answer": str(page), "answer_format": "Int", "gold_pages": [page],
              "evidence_sources": ["Figure"], "visual": True, "input_type": "image", "pair": None,
              "query_image": image_path(page), "source": "generated"} for page in image_only])


def image_pages_of(pdf: Path) -> list[int]:
    """Pages that list at least one real picture (soft masks and stencils are not pictures)."""
    listing = subprocess.run(["pdfimages", "-list", str(pdf)], capture_output=True, text=True,
                             check=True).stdout.splitlines()[2:]
    return sorted({int(cols[0]) for cols in (line.split() for line in listing) if len(cols) > 2 and cols[2] == "image"})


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
    by_doc: dict[str, list[dict]] = {}
    for c in _candidates(json.loads(samples_path.read_text())):
        by_doc.setdefault(c["doc_id"], []).append(c)
    eligible = [d for d, cs in by_doc.items() if len(cs) >= N_PAIRS + 1 and sum(c["visual"] for c in cs) >= N_PAIRS]
    eligible.sort(key=lambda d: (-sum(c["visual"] for c in by_doc[d]), d))  # most visual questions first

    chosen: list[list[dict]] = []
    for doc in eligible[:MAX_DOWNLOADS]:
        if len(chosen) == N_DOCS:
            break
        pdf = _download_doc(doc)
        pages = _page_count(pdf)
        if pages > MAX_PAGES:
            print(f"  skip {doc}: {pages} pages")
            continue
        rows = build_doc_questions(doc, by_doc[doc], image_pages_of(pdf),
                                   lambda page, rel: extract_query_image(pdf, page, OUT / rel))
        print(f"  {'take' if rows else 'skip'} {doc}: {pages} pages")
        if rows:
            chosen.append(rows)
    if len(chosen) < N_DOCS:
        raise RuntimeError(f"only {len(chosen)} documents qualify (need {N_DOCS})")

    with open(OUT / "goldset.jsonl", "w") as f:
        for d, rows in enumerate(chosen, 1):
            for q, r in enumerate(rows, 1):
                pair = f"d{d:02d}-{r['pair']}" if r["pair"] else None
                f.write(json.dumps({"id": f"d{d:02d}-q{q:02d}", **r, "pair": pair}, ensure_ascii=False) + "\n")
    print(f"wrote {OUT / 'goldset.jsonl'}: {N_DOCS} documents x {len(chosen[0])} questions")


if __name__ == "__main__":
    main()
