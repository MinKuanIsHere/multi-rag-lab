"""Build the read-only showcase: one self-contained HTML file for GitHub Pages (docs/index.html).

It is the same frontend in static mode, with the overview page, both reports and the evaluation cases (round 1, with ground
truth) embedded; page thumbnails and query images become low-resolution data URIs. Live sessions are left out.

Run inside docker: python -m eval.showcase
Check the page texts in docs/index.html against the pipeline (no API calls, rag.db is only read): python -m eval.showcase --check
"""
import argparse
import asyncio
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from unittest import mock

from rag_api import config, pipelines
from rag_api.export import WEB_DIR, case_detail
from rag_api.gateway import Usage, image_data_url
from rag_api.models import model_specs
from rag_api.store import Store

from . import embedding_map
from .annotations import load_annotations
from .overview import from_dir

OUT = Path("docs/index.html")
THUMB_WIDTH, THUMB_QUALITY = 400, 70
MAP_THUMB_WIDTH, MAP_THUMB_QUALITY = 320, 60
FILE_FIELDS = ("id", "name", "kind", "size_bytes", "pages", "ingest_ms", "status", "progress", "error")
TEXT_METHODS = ("text", "mix")  # image RAG gives the model no page text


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


def _answered_from(events: list[dict], method: str) -> list[int] | None:
    """The recorded ranking a method answered from, or None when it never reached the answer step."""
    mine = [e for e in events if e["method"] == method]
    if not any(e["type"] == "step_start" and e["step"] == "generate" for e in mine):
        return None
    return [p["page_id"] for p in [e for e in mine if e["type"] == "retrieval"][-1]["pages"]]


def _has_text_layer(pages: list[dict]) -> bool:
    return any((p["text"] or "").strip() for p in pages)


def _page_texts(store: Store, cases: list[dict]) -> dict:
    """The page texts the model read when it answered: once per page and method, only for pages an answer used."""
    out = {"pages": config.CONTEXT_K, "mix_chars": pipelines.MIX_PAGE_TEXT_CHARS, "no_text_layer": [], "cut": [],
           **{method: {} for method in TEXT_METHODS}}
    for detail in cases:
        case_id = detail["case"]["id"]
        pages, chunks = {p["id"]: p for p in store.list_pages(case_id)}, store.list_chunks(case_id)
        if not _has_text_layer(list(pages.values())):
            out["no_text_layer"].append(case_id)
            continue
        for item in detail["turns"]:
            for method in TEXT_METHODS:
                for pid in (_answered_from(item["events"], method) or [])[:config.CONTEXT_K]:
                    out[method].setdefault(f"p{pid}", pipelines.answer_text(method, pages[pid], chunks))
        out["cut"] += [f"p{pid}" for pid, p in pages.items()
                       if f"p{pid}" in out["mix"] and len(p["text"] or "") > pipelines.MIX_PAGE_TEXT_CHARS]
    return out


def build_showcase(store: Store, eval_dir: Path, overview: str) -> str:
    cache: dict[str, str] = {}
    thumbs: dict[str, str] = {}
    cases = [_embed_images(store, c["id"], case_detail(store, c["id"], eval_dir), cache, thumbs)
             for c in store.list_cases() if c["source"] == "eval"]
    report = {lang: (eval_dir / name).read_text() if (eval_dir / name).exists() else None
              for lang, name in (("en", "report.html"), ("zh-TW", "report.zh-TW.html"))}
    data = {"overview": overview, "report": report, "cases": cases, "thumbs": thumbs,
            "files": {str(c["case"]["id"]): c["files"] for c in cases}, **_maps(store, eval_dir, thumbs),
            "texts": _page_texts(store, cases)}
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


# --- the check: the page against the messages the pipeline really sends ---------------------------------------------
class _RecordingGateway:
    """Stands in for the model: keeps the messages of the answer step and calls nothing."""

    async def chat_stream(self, messages, *, alias, tags):
        self.messages = messages
        yield Usage()


class _AnswerStep(pipelines._Run):
    """The pipeline from the answer step on: the recorded rerank order replaces the stages before it."""
    recorded: list[int]

    async def page_refs_and_rerank(self) -> None:
        self.set_stage("rerank", self.recorded)


def _sent(store: Store, turn: dict, method: str, ranking: list[int]) -> tuple[list[str], list[str]]:
    """Page texts and page images (as paths) in the message this method's answer step sends for a recorded turn."""
    gateway, image = _RecordingGateway(), turn["query_image_path"]
    run = _AnswerStep(store, gateway, turn["case_id"], turn["id"], method,
                      pipelines.Query(turn["query_text"], Path(image) if image else None))
    run.recorded = ranking
    with mock.patch.object(pipelines, "image_data_url", lambda path, max_width: str(path)):
        asyncio.run(run.finish())
    content = gateway.messages[1]["content"]
    question = next(i for i, part in enumerate(content) if part.get("text", "").startswith("Question: "))
    return ([p["text"] for p in content[:question] if p["type"] == "text"],
            [p["image_url"]["url"] for p in content[:question] if p["type"] == "image_url"])


def _shown(texts: dict, events: list[dict], method: str) -> list[str | None] | None:
    """What the page lists for one answer, looked up in the embedded data the way web/app.js does it."""
    ranking = _answered_from(events, method)
    return None if ranking is None else [texts[method].get(f"p{pid}") for pid in ranking[:texts["pages"]]]


def _check_texts(data: dict, store: Store, eval_dir: Path) -> list[tuple[str, bool, str]]:
    texts, on_page = data["texts"], {t["turn"]["id"]: t["events"] for c in data["cases"] for t in c["turns"]}
    pages = {c["case"]["id"]: {p["id"]: p for p in store.list_pages(c["case"]["id"])} for c in data["cases"]}
    no_text = {case_id for case_id, own in pages.items() if not _has_text_layer(list(own.values()))}
    wrong, wrong_empty = [], []
    count, blank, used = dict.fromkeys(TEXT_METHODS, 0), dict.fromkeys(TEXT_METHODS, 0), {m: set() for m in TEXT_METHODS}
    cut, limits, image_only = set(), set(), 0
    for turn_id, ann in load_annotations(eval_dir).items():
        if ann["round"] > 1:
            continue
        turn = store.get_turn(turn_id)
        own, events = pages[turn["case_id"]], store.events_after(turn_id, 0)
        for method in TEXT_METHODS:
            at, ranking = f"{ann['id']} {method}", _answered_from(events, method)
            shown = _shown(texts, on_page[turn_id], method)
            if ranking is None:
                if shown is not None or turn["case_id"] not in no_text:
                    wrong_empty.append(at)
                continue
            sent, images = _sent(store, turn, method, ranking)
            top = [own[pid] for pid in ranking[:config.CONTEXT_K]]
            if images != ([p["image_path"] for p in top] if method == "mix" else []):
                wrong.append(f"{at}: page images")
            if turn["case_id"] in no_text:  # the page says that the model got only the images
                image_only += 1
                if method != "mix" or any(text.split(" ", 1)[1].strip() for text in sent):
                    wrong_empty.append(at)
                continue
            if shown != sent:
                wrong.append(at)
            count[method] += len(sent)
            used[method] |= {f"p{p['id']}" for p in top}
            for page, text in zip(top, sent, strict=True):
                body = text.removeprefix(f"[p.{page['page_no']}] ")
                blank[method] += not body.strip()
                if method == "mix" and len(body) < len(page["text"]):
                    cut.add(f"p{page['id']}")
                    limits.add(len(body))
    unused = [f"{m} {key}" for m in TEXT_METHODS for key in texts[m].keys() - used[m]]
    notes_ok = set(texts["cut"]) == cut and limits <= {texts["mix_chars"]}
    tally = lambda n: ", ".join(f"{m} {n[m]}" for m in TEXT_METHODS)  # noqa: E731
    return [("page texts", not wrong and all(count.values()),
             f"{tally(count)} compared with the messages sent (blank pages: {tally(blank)}); differences: {wrong or 'none'}"),
            ("no text layer", not wrong_empty and set(texts["no_text_layer"]) == no_text,
             f"cases {sorted(texts['no_text_layer'])}, {image_only} answers from images only; differences: {wrong_empty or 'none'}"),
            ("cut pages", notes_ok, f"{len(cut)} pages cut to {sorted(limits)} characters, {len(texts['cut'])} marked"),
            ("unused pages", not unused, f"{sum(len(texts[m]) for m in TEXT_METHODS)} texts stored; unused: {unused or 'none'}")]


def check(html: str, eval_dir: Path, db_path: Path) -> list[tuple[str, bool, str]]:
    """Runs on a temporary copy of the database, because opening a Store and running a pipeline both write to it."""
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "rag.db"
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as source, closing(sqlite3.connect(copy)) as target:
            source.backup(target)
        results = _check_texts(embedding_map.page_data(html), Store(copy), eval_dir)
    size, limit = len(html.encode()), embedding_map.MAX_PAGE_BYTES
    return [*results, ("page size", size <= limit, f"{size} bytes, limit {limit}")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help=f"check the page texts in {OUT} instead of building it")
    eval_dir = config.DATA_DIR / "eval"
    if parser.parse_args().check:
        results = check(OUT.read_text(), eval_dir, config.DB_PATH)
        for name, ok, detail in results:
            print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        raise SystemExit(0 if all(ok for _, ok, _ in results) else 1)
    html = build_showcase(Store(config.DB_PATH), eval_dir, from_dir(eval_dir, config.DB_PATH, model_specs()))
    OUT.write_text(html)
    print(f"wrote {OUT} ({len(html.encode()) / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
