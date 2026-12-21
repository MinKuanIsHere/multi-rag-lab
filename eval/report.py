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


def build_report(results: list[dict], gold: dict[str, dict], ingest_ms: dict[str, int]) -> str:
    first = [r for r in results if r["round"] == 1]

    summary = []
    for m in METHODS:
        for t in INPUT_TYPES:
            rows = [r for r in first if r["method"] == m and r["input_type"] == t]
            if not rows:
                continue
            g = lambda r: gold[r["id"]]["gold_pages"]
            scores = [r["score"] for r in rows if r.get("score") is not None]
            summary.append([m, t, *(_f(mean(hit_at_k(r["ranked_page_nos"], g(r), k) for r in rows)) for k in (1, 3, 5)),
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
        question = html.escape(g.get("question") or "(image only)")
        detail.append([g["id"], g["input_type"], question, " ".join(f"p.{p}" for p in g["gold_pages"]), *cells])

    ingest = [[html.escape(doc), _s(ms)] for doc, ms in ingest_ms.items()]
    rounds = len({r["round"] for r in results})
    return f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><title>multi-rag-lab report</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;margin:24px;color:#1d2330}}table{{border-collapse:collapse;margin:8px 0 24px}}
td,th{{border:1px solid #d5d9e1;padding:4px 8px;vertical-align:top;text-align:left}}th{{background:#eef1f6}}
b{{color:#1a7f37}}.err{{color:#b02a2a}}small{{color:#5a6478}}</style></head><body>
<h1>multi-rag-lab：文字 / 圖片 / 混合 RAG 比較</h1>
<p>{len(gold)} 題 × {len(METHODS)} 種方法；準確度取第 1 輪，延遲與 token 取 {rounds} 輪中位數。</p>
<h2>1. 準確度（method × 輸入類型）</h2>
{_table(["method", "input", "Hit@1", "Hit@3", "Hit@5", "MRR", "答案分數", "n"], summary)}
<h2>2. 效率（中位數）</h2>
{_table(["method", *steps, "total", "tokens in", "tokens out", "LLM calls"], efficiency)}
<h3>Ingest（每份文件一次）</h3>
{_table(["document", "ingest"], ingest)}
<h2>3. 逐題明細</h2>
<p>粗體綠色 = 命中正確頁。</p>
{_table(["id", "input", "question", "gold", *METHODS], detail)}
<h2>4. 限制說明</h2>
<p>本報告為案例研究：每種輸入類型只有 3～4 題，差異不具統計顯著性，結論僅供觀察。延遲為經過 API 的端到端時間，受網路與服務負載影響。
答案分數依 MMLongBench-Doc 官方規則；純圖片題沒有標準答案，只計檢索指標。</p>
<p><small>資料：MMLongBench-Doc（CC BY-NC 4.0，僅供研究）。</small></p>
</body></html>"""


def main() -> None:
    gold = {r["id"]: r for r in map(json.loads, (OUT / "goldset.jsonl").read_text().splitlines())}
    results = [json.loads(line) for line in (OUT / "results.jsonl").read_text().splitlines()]
    ingest_ms = json.loads((OUT / "ingest.json").read_text())
    (OUT / "report.html").write_text(build_report(results, gold, ingest_ms))
    print(f"wrote {OUT / 'report.html'}")


if __name__ == "__main__":
    main()
