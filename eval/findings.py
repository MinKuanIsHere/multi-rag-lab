"""Facts computed from round-1 results, shared by the report and the overview page."""
import re
from statistics import mean

METHODS = ("text", "image", "mix")
INPUT_TYPES = ("text", "image", "text+image")
PAGE_REF = re.compile(r"\bpage\s+(\d+)", re.I)


def gold_rank(ranked: list[int], gold_pages: list[int]) -> int | None:
    return next((i for i, p in enumerate(ranked, 1) if p in gold_pages), None)


def _first(results: list[dict], gold: dict) -> list[dict]:
    return [r for r in results if r["round"] == 1 and r["id"] in gold]


def hit1(results: list[dict], gold: dict) -> dict[tuple[str, str], float]:
    """Hit@1 per (method, input type), plus (method, "all")."""
    rows = _first(results, gold)
    out = {}
    for m in METHODS:
        for x in (*INPUT_TYPES, "all"):
            sel = [r for r in rows if r["method"] == m and (x == "all" or gold[r["id"]]["input_type"] == x)]
            if sel:
                out[(m, x)] = mean(gold_rank(r["ranked_page_nos"], gold[r["id"]]["gold_pages"]) == 1 for r in sel)
    return out


def rrf_finding(results: list[dict], gold: dict, textless: dict[str, tuple[int, int]]) -> dict | None:
    """Mixed RAG behind the better single method on some input type, explained by the document with the largest
    share of text-less pages. None when mixed RAG is never behind or no page counts are known."""
    acc = hit1(results, gold)
    behind = [x for x in INPUT_TYPES if ("mix", x) in acc and
              acc[("mix", x)] < max(acc.get(("text", x), 0), acc.get(("image", x), 0))]
    if not behind or not textless:
        return None
    doc, (n, total) = max(textless.items(), key=lambda kv: kv[1][0] / max(kv[1][1], 1))
    x = behind[-1]
    return {"doc": doc, "n": n, "total": total, "input_type": x, "mix": acc[("mix", x)],
            "image": acc.get(("image", x))}


def worked_examples(results: list[dict], gold: dict) -> list[dict]:
    """One round-1 question per input type: the first where the methods disagree on Hit@1, else the first."""
    rows = _first(results, gold)
    out = []
    for x in INPUT_TYPES:
        ids = list(dict.fromkeys(r["id"] for r in rows if gold[r["id"]]["input_type"] == x))
        if not ids:
            continue

        def methods(qid):
            g = gold[qid]["gold_pages"]
            return {r["method"]: {"top": r["ranked_page_nos"][:3], "rank": gold_rank(r["ranked_page_nos"], g),
                                  "score": r.get("score")} for r in rows if r["id"] == qid}

        split = [q for q in ids if len({m["rank"] == 1 for m in methods(q).values()}) > 1]
        qid = (split or ids)[0]
        g = gold[qid]
        case_id = next(r["case_id"] for r in rows if r["id"] == qid)
        out.append({"id": qid, "input_type": x, "question": g.get("question"), "gold_pages": g["gold_pages"],
                    "reference": g.get("answer"), "case_id": case_id, "methods": methods(qid)})
    return out


def page_reference_mismatches(results: list[dict], gold: dict) -> list[dict]:
    """Questions that say "page N" where N is not a gold PDF page (printed page labels differ from PDF order)."""
    rows = _first(results, gold)
    out = []
    for qid, g in gold.items():
        match = PAGE_REF.search(g.get("question") or "")
        if not match or int(match.group(1)) in g["gold_pages"]:
            continue
        ranks = {r["method"]: gold_rank(r["ranked_page_nos"], g["gold_pages"]) for r in rows if r["id"] == qid}
        out.append({"id": qid, "mentioned": int(match.group(1)), "gold_pages": g["gold_pages"], "ranks": ranks})
    return out
