"""Case detail shape shared by the API and the single-file HTML export."""
import json
from pathlib import Path

from .gateway import image_data_url
from .store import Store

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
THUMB_WIDTH = 400


def case_detail(store: Store, case_id: int) -> dict:
    turns = []
    for t in store.list_turns(case_id):
        turn = {**t, "query_image_url": f"/turns/{t['id']}/query.jpg" if t["query_image_path"] else None}
        turns.append({"turn": turn, "events": store.events_after(t["id"], 0)})
    return {"case": store.get_case(case_id), "files": store.list_files(case_id), "turns": turns}


def _inline_images(store: Store, case_id: int, detail: dict) -> dict:
    page_paths = {p["id"]: p["image_path"] for p in store.list_pages(case_id)}
    cache: dict[str, str] = {}

    def data_url(path: str) -> str:
        if path not in cache:
            cache[path] = image_data_url(Path(path), max_width=THUMB_WIDTH)
        return cache[path]

    for item in detail["turns"]:
        turn = item["turn"]
        if turn["query_image_path"]:
            turn["query_image_url"] = data_url(turn["query_image_path"])
        turn.pop("query_image_path", None)
        for event in item["events"]:
            for page in event.get("pages", []):
                path = page_paths.get(page["page_id"])
                page["thumb"] = data_url(path) if path else ""
    return detail


def export_case(store: Store, case_id: int) -> str:
    detail = _inline_images(store, case_id, case_detail(store, case_id))
    # Escape every "<" so no text (e.g. "<!--<script>") can change how the browser parses this script block.
    data = json.dumps(detail, ensure_ascii=False).replace("<", "\\u003c")
    html = (WEB_DIR / "index.html").read_text()
    html = html.replace('<link rel="stylesheet" href="/static/style.css">',
                        f"<style>\n{(WEB_DIR / 'style.css').read_text()}\n</style>")
    html = html.replace('<script src="/static/app.js"></script>',
                        f'<script id="case-data" type="application/json">{data}</script>\n'
                        f"<script>\n{(WEB_DIR / 'app.js').read_text()}\n</script>")
    return html
