"""results.jsonl + goldset.jsonl -> one self-contained report.html (spec §6.4).

Run inside docker: python -m eval.report
"""
import html
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

OUT = Path("data/eval")
METHODS = ("text", "image", "mix")
INPUT_TYPES = ("text", "image", "text+image")
UI_BASE = "http://localhost:8000"


def hit_at_k(ranked: list[int], gold: list[int], k: int) -> int:
    return int(any(p in gold for p in ranked[:k]))


def mrr(ranked: list[int], gold: list[int]) -> float:
    return next((1.0 / i for i, p in enumerate(ranked, 1) if p in gold), 0.0)


def _s(ms: float) -> str:
    return f"{ms / 1000:.1f}s"


def _f(x) -> str:
    return "—" if x is None else f"{x:.2f}"


def _table(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


TEXT = {
    "en": {
        "html_lang": "en", "title": "multi-rag-lab: text vs image vs mixed RAG",
        "intro": "{n} questions × {m} methods; accuracy from round 1, latency and tokens are medians over {r} rounds.",
        "h_acc": "1. Accuracy (method × input type)", "answer_score": "answer score",
        "h_eff": "2. Efficiency (medians)", "h_ingest": "Ingest (once per document)", "document": "document",
        "h_detail": "3. Per-question detail", "hit_note": "Bold green = a correct (gold) page.",
        "question": "question", "image_only": "(image only)",
        "h_limits": "4. Limitations",
        "limits": "This report is a case study: each input type has only 3–4 questions, so differences are not "
                  "statistically significant and are observations only. Latency is end-to-end through the APIs and "
                  "depends on network and service load. Answers are scored with the official MMLongBench-Doc rules; "
                  "image-only questions have no reference answer and are scored on retrieval only.",
        "data": "Data: MMLongBench-Doc (CC BY-NC 4.0, research use only).",
    },
    "zh-TW": {
        "html_lang": "zh-Hant", "title": "multi-rag-lab：文字 / 圖片 / 混合 RAG 比較",
        "intro": "{n} 題 × {m} 種方法；準確度取第 1 輪，延遲與 token 取 {r} 輪中位數。",
        "h_acc": "1. 準確度（method × 輸入類型）", "answer_score": "答案分數",
        "h_eff": "2. 效率（中位數）", "h_ingest": "Ingest（每份文件一次）", "document": "文件",
        "h_detail": "3. 逐題明細", "hit_note": "粗體綠色 = 命中正確頁。",
        "question": "問題", "image_only": "（純圖片）",
        "h_limits": "4. 限制說明",
        "limits": "本報告為案例研究：每種輸入類型只有 3～4 題，差異不具統計顯著性，結論僅供觀察。延遲為經過 API 的端到端時間，"
                  "受網路與服務負載影響。答案分數依 MMLongBench-Doc 官方規則；純圖片題沒有標準答案，只計檢索指標。",
        "data": "資料：MMLongBench-Doc（CC BY-NC 4.0，僅供研究）。",
    },
}


def build_report(results: list[dict], gold: dict[str, dict], ingest_ms: dict[str, int], lang: str = "en") -> str:
    t = TEXT[lang]
    first = [r for r in results if r["round"] == 1]

    summary = []
    for m in METHODS:
        for input_type in INPUT_TYPES:
            rows = [r for r in first if r["method"] == m and r["input_type"] == input_type]
            if not rows:
                continue
            g = lambda r: gold[r["id"]]["gold_pages"]
            scores = [r["score"] for r in rows if r.get("score") is not None]
            summary.append([m, input_type, *(_f(mean(hit_at_k(r["ranked_page_nos"], g(r), k) for r in rows)) for k in (1, 3, 5)),
                            _f(mean(mrr(r["ranked_page_nos"], g(r)) for r in rows)),
                            _f(mean(scores) if scores else None), str(len(rows))])

    efficiency = []
    steps = sorted({s for r in results for s in r["step_ms"]})
    for m in METHODS:
        rows = [r for r in results if r["method"] == m]
        if not rows:
            continue
        step_cells = [_s(median(r["step_ms"][s] for r in rows if s in r["step_ms"]))
                      if any(s in r["step_ms"] for r in rows) else "—" for s in steps]
        efficiency.append([m, *step_cells, _s(median(r["total_ms"] for r in rows)),
                           f"{median(r['tokens_in'] for r in rows):.0f}", f"{median(r['tokens_out'] for r in rows):.0f}",
                           f"{median(r['llm_calls'] for r in rows):.0f}"])

    detail = []
    for item_id, g in gold.items():
        cells = []
        for m in METHODS:
            r = next((r for r in first if r["id"] == item_id and r["method"] == m), None)
            if r is None:
                cells.append("—")
                continue
            pages = " ".join(f"<b>p.{p}</b>" if p in g["gold_pages"] else f"p.{p}" for p in r["ranked_page_nos"][:5])
            score = "" if r.get("score") is None else f" · score {r['score']:.2f}"
            err = f" · <span class=err>{html.escape(r['error'])}</span>" if r.get("error") else ""
            link = f'<a href="{UI_BASE}/#case={r["case_id"]}">case {r["case_id"]}</a>'
            cells.append(f"{pages}{score}{err}<br><small>{html.escape((r['answer'] or '')[:160])}</small><br>{link}")
        question = html.escape(g.get("question") or t["image_only"])
        detail.append([g["id"], g["input_type"], question, " ".join(f"p.{p}" for p in g["gold_pages"]), *cells])

    ingest = [[html.escape(doc), _s(ms)] for doc, ms in ingest_ms.items()]
    rounds = len({r["round"] for r in results})
    return f"""<!doctype html><html lang="{t['html_lang']}"><head><meta charset="utf-8"><title>multi-rag-lab report</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;margin:24px;color:#1d2330}}table{{border-collapse:collapse;margin:8px 0 24px}}
td,th{{border:1px solid #d5d9e1;padding:4px 8px;vertical-align:top;text-align:left}}th{{background:#eef1f6}}
b{{color:#1a7f37}}.err{{color:#b02a2a}}small{{color:#5a6478}}</style></head><body>
<h1>{t['title']}</h1>
<p>{t['intro'].format(n=len(gold), m=len(METHODS), r=rounds)}</p>
<h2>{t['h_acc']}</h2>
{_table(["method", "input", "Hit@1", "Hit@3", "Hit@5", "MRR", t["answer_score"], "n"], summary)}
<h2>{t['h_eff']}</h2>
{_table(["method", *steps, "total", "tokens in", "tokens out", "LLM calls"], efficiency)}
<h3>{t['h_ingest']}</h3>
{_table([t["document"], "ingest"], ingest)}
<h2>{t['h_detail']}</h2>
<p>{t['hit_note']}</p>
{_table(["id", "input", t["question"], "gold", *METHODS], detail)}
<h2>{t['h_limits']}</h2>
<p>{t['limits']}</p>
<p><small>{t['data']}</small></p>
</body></html>"""


def main() -> None:
    gold = {r["id"]: r for r in map(json.loads, (OUT / "goldset.jsonl").read_text().splitlines())}
    results = [json.loads(line) for line in (OUT / "results.jsonl").read_text().splitlines()]
    ingest_ms = json.loads((OUT / "ingest.json").read_text())
    for lang, name in (("en", "report.html"), ("zh-TW", "report.zh-TW.html")):
        (OUT / name).write_text(build_report(results, gold, ingest_ms, lang))
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
