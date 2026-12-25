"""Build the read-only showcase: one self-contained HTML file for GitHub Pages (docs/index.html).

It is the same frontend in static mode, with the overview page, both reports and the evaluation cases (round 1, with ground
truth) embedded; page thumbnails and query images become low-resolution data URIs. Live sessions are left out.

Run inside docker: python -m eval.showcase
"""
import json
from pathlib import Path

from rag_api import config
from rag_api.export import WEB_DIR, case_detail
from rag_api.gateway import image_data_url
from rag_api.models import model_specs
from rag_api.store import Store

from . import embedding_map
from .overview import from_dir

OUT = Path("docs/index.html")
THUMB_WIDTH, THUMB_QUALITY = 400, 70
MAP_THUMB_WIDTH, MAP_THUMB_QUALITY = 320, 60
FILE_FIELDS = ("id", "name", "kind", "size_bytes", "pages", "ingest_ms", "status", "progress", "error")


def _embed_images(store: Store, case_id: int, detail: dict, cache: dict[str, str], thumbs: dict[str, str]) -> dict:
    """Query images inline; page thumbnails once each in `thumbs`, referenced by key from every retrieval stage."""
    page_paths = {p["id"]: p["image_path"] for p in store.list_pages(case_id)}

    def data_url(path: str | None) -> str:
        if not path or not Path(path).is_file():
            return ""
        if path not in cache:
            cache[path] = image_data_url(Path(path), max_width=THUMB_WIDTH, quality=THUMB_QUALITY)
        return cache[path]

    for item in detail["turns"]:
        turn = item["turn"]
        turn["query_image_url"] = data_url(turn.pop("query_image_path", None)) or None
        for event in item["events"]:
            for page in event.get("pages", []):
                key = f"p{page['page_id']}"
                thumbs.setdefault(key, data_url(page_paths.get(page["page_id"])))
                page["thumb"] = key
    detail["files"] = [{k: f[k] for k in FILE_FIELDS} for f in detail["files"]]  # no server paths
    return detail


def _maps(store: Store, eval_dir: Path, thumbs: dict[str, str]) -> dict:
    """The embedding maps, when eval.embedding_map has been run, plus smaller thumbnails of the pages no ranking shows."""
    path = eval_dir / embedding_map.FILE
    if not path.exists():
        return {}
    maps = json.loads(path.read_text())
    extra = {f"p{p['id']}": image_data_url(Path(p["image_path"]), max_width=MAP_THUMB_WIDTH, quality=MAP_THUMB_QUALITY)
             for case_id in maps["cases"] for p in store.list_pages(int(case_id)) if f"p{p['id']}" not in thumbs}
    return {"maps": {**maps, "thumbs": extra}}


def build_showcase(store: Store, eval_dir: Path, overview: str) -> str:
    cache: dict[str, str] = {}
    thumbs: dict[str, str] = {}
    cases = [_embed_images(store, c["id"], case_detail(store, c["id"], eval_dir), cache, thumbs)
             for c in store.list_cases() if c["source"] == "eval"]
    report = {lang: (eval_dir / name).read_text() if (eval_dir / name).exists() else None
              for lang, name in (("en", "report.html"), ("zh-TW", "report.zh-TW.html"))}
    data = {"overview": overview, "report": report, "cases": cases, "thumbs": thumbs,
            "files": {str(c["case"]["id"]): c["files"] for c in cases}, **_maps(store, eval_dir, thumbs)}
    # Escape every "<" so no embedded text (reports, answers) can end or reopen this script block.
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")

    page = (WEB_DIR / "index.html").read_text()
    page = page.replace('<link rel="stylesheet" href="/static/style.css">',
                        f"<style>\n{(WEB_DIR / 'style.css').read_text()}\n</style>")
    for name in ("marked.umd.js", "purify.min.js"):
        page = page.replace(f'<script src="/static/vendor/{name}"></script>',
                            f"<script>\n{(WEB_DIR / 'vendor' / name).read_text()}\n</script>")
    page = page.replace('<script src="/static/app.js"></script>',
                        f'<script id="showcase-data" type="application/json">{payload}</script>\n'
                        "<script>window.SHOWCASE = JSON.parse(document.getElementById('showcase-data').textContent);"
                        "</script>\n"
                        f"<script>\n{(WEB_DIR / 'app.js').read_text()}\n</script>")
    return page


def main() -> None:
    eval_dir = config.DATA_DIR / "eval"
    html = build_showcase(Store(config.DB_PATH), eval_dir, from_dir(eval_dir, config.DB_PATH, model_specs()))
    OUT.write_text(html)
    print(f"wrote {OUT} ({len(html.encode()) / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
