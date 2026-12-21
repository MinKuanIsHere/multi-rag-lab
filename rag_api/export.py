"""Case detail shape shared by the API, the MCP server and the showcase build."""
from pathlib import Path

from eval.annotations import load_annotations

from .store import Store

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def case_detail(store: Store, case_id: int, eval_dir: Path | None = None) -> dict:
    """Turns with their events; evaluation turns carry `eval` (ground truth + outcomes) and only round 1 is shown."""
    annotations = load_annotations(eval_dir) if eval_dir else {}
    turns = []
    for t in store.list_turns(case_id):
        ann = annotations.get(t["id"])
        if ann and ann["round"] > 1:
            continue  # rounds 2-3 exist only for latency medians
        turn = {**t, "query_image_url": f"/turns/{t['id']}/query.jpg" if t["query_image_path"] else None}
        if ann:
            turn["eval"] = ann
        turns.append({"turn": turn, "events": store.events_after(t["id"], 0)})
    return {"case": store.get_case(case_id), "files": store.list_files(case_id), "turns": turns}
