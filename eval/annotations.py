"""Ground truth and per-method outcomes for evaluation turns, keyed by turn_id (from results.jsonl + goldset.jsonl)."""
import json
from pathlib import Path


def load_annotations(eval_dir: Path) -> dict[int, dict]:
    results_path, gold_path = eval_dir / "results.jsonl", eval_dir / "goldset.jsonl"
    if not results_path.exists() or not gold_path.exists():
        return {}
    gold = {g["id"]: g for g in map(json.loads, gold_path.read_text().splitlines())}
    out: dict[int, dict] = {}
    for r in map(json.loads, results_path.read_text().splitlines()):
        g = gold.get(r["id"])
        if g is None:
            continue
        ann = out.setdefault(r["turn_id"], {"round": r["round"], "id": r["id"], "input_type": g["input_type"],
                                            "gold_pages": g["gold_pages"], "reference": g.get("answer"),
                                            "methods": {}})
        rank = lambda ranked: next((i for i, p in enumerate(ranked, 1) if p in g["gold_pages"]), None)  # noqa: E731
        retrieve = r.get("stage_rankings", {}).get("retrieve")  # absent in results from before v4
        ann["methods"][r["method"]] = {"rank": rank(r["ranked_page_nos"]), "score": r.get("score"),
                                       "pred": r.get("pred"),
                                       "retrieval_rank": rank(retrieve) if retrieve is not None else None}
    return out
