"""results.jsonl + goldset.jsonl -> an academic-style report (English and Traditional Chinese).

Run inside docker: python -m eval.report
"""
import html
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

from rag_api.models import ModelSpec, model_specs

from . import figures, findings
from .references import BIBTEX, REFERENCES

OUT = Path("data/eval")
DB = Path("data/rag.db")
METHODS = ("text", "image", "mix")
INPUT_TYPES = ("text", "image", "text+image")
STEP_ORDER = ("caption", "embed_query", "retrieve", "generate")
UI_BASE = "http://localhost:8000"

# Experimental settings, mirrored from rag_api/config.py and litellm/config.yaml.
SETTINGS = [
    ("Pages retrieved per method (for Hit@k / MRR)", "5"), ("Pages sent to the generator (k)", "3"),
    ("Text chunk size / overlap", "800 / 100 characters"), ("PDF render resolution", "200 DPI, one JPEG per page"),
    ("Generation temperature", "0 (thinking disabled)"), ("RRF constant k", "60"),
    ("Mixed RAG candidates per ranking", "20 pages"), ("Rounds", "3 (accuracy from round 1, latency medians over all)"),
    ("Page limit per PDF", "60"), ("Vector index", "FAISS IndexFlatIP, cosine on L2-normalised vectors"),
    ("Client machine", "WSL2, 16 CPU cores, 7.6 GB RAM, no GPU"),
]

T = {
    "en": {
        "lang": "en",
        "title": "Text, Image or Both? Comparing Text RAG, Image RAG and Mixed RAG on Uploaded Documents",
        "byline": "MinKuanIsHere · Experiment run {date} (UTC) · Personal experiment report, not peer-reviewed",
        "other": '<a href="report.zh-TW.html">Traditional Chinese version</a>',
        "callout": "⚠ <b>Personal experiment</b> — a personal learning experiment on a small sample, prepared and run "
                   "by one person. It is not a production service and has not been peer-reviewed.",
        "abstract": "Abstract",
        "abs": [("Background", "Retrieval-augmented generation (RAG) over uploaded documents usually retrieves "
                               "parsed text. Screenshot-based retrieval {pixelrag} keeps charts, tables and layout "
                               "that text extraction loses."),
                ("Objective", "To compare text RAG, image RAG and mixed RAG (reciprocal rank fusion {rrf}) on "
                              "text, image and text+image questions, for retrieval accuracy, answer quality, "
                              "latency and token cost."),
                ("Methods", "{n} questions on {d} English PDFs from MMLongBench-Doc {mmlb} (4 text questions, "
                            "3 image-only and 3 text+image questions generated from evidence pages) were asked "
                            "through the same HTTP API as the demo platform. All three methods share one "
                            "generator, prompt and k; latency is the median of {r} rounds."),
                ("Results", "{best}"),
                ("Conclusions", "{conclusion} The differences are observations, not significant results.")],
        "conclusion": "On this small sample, {best} had the highest overall Hit@1 ({score}), and {cheap} was the "
                      "cheapest per question ({tokens} input tokens).",
        "rrf_clause": " Plain RRF fusion fell behind the best single method on some input types; Section 4 traces "
                      "this to pages without a text layer.",
        "and": " and ",
        "keywords": "<b>Keywords:</b> retrieval-augmented generation; multimodal retrieval; document screenshots; "
                    "reciprocal rank fusion; evaluation",
        "best": "Best Hit@1 per input type: {items}. Median end-to-end time per question: {times}.",
        "h_intro": "1 Introduction",
        "intro": "When a user uploads a PDF and asks about it, a RAG system must find the right page before it can "
                 "answer. Text RAG embeds extracted text; it is cheap but blind to figures and to pages without a "
                 "text layer. Image RAG embeds page screenshots with a multimodal model {pixelrag}; mixed RAG fuses "
                 "both rankings {rrf}. This personal experiment asks which approach works for which kind of question "
                 "and at what cost (Table 1).",
        "rq_caption": "Research questions.",
        "rq": [("RQ1", "For text, image and text+image questions, how accurate is each method's retrieval (Hit@k, MRR) "
                       "and answer?"),
               ("RQ2", "What does each method cost in latency and tokens?")],
        "h_methods": "2 Methods", "h_sys": "2.1 System", "h_data": "2.2 Dataset", "h_design": "2.3 Design and procedure",
        "h_measures": "2.4 Measures", "h_settings": "2.5 Experimental settings",
        "h_repro": "2.6 Software and reproducibility",
        "sys": "Figure 1 shows the system, Figure 2 how the three methods differ step by step, and Figure 3 the "
               "ingest pipeline. PDFs are rendered to one image per page with PixelRAG {pixelrag} and their "
               "text is extracted per page. Text chunks are embedded with bge-m3 {bgem3}, page images with a "
               "multimodal embedding model, and both are stored in per-document FAISS indices {faiss}. Text RAG "
               "searches chunks and maps them to pages; image RAG searches page images (query images are embedded "
               "directly); mixed RAG fuses both page rankings with RRF {rrf}. Every model call goes through a LiteLLM "
               "proxy {litellm}, which records tokens and latency.",
        "fig_arch": "System architecture. All model calls pass through the LiteLLM proxy.",
        "fig_methods": "How the three methods differ: what is embedded and retrieved at each step, and which model "
                       "does it.",
        "fig_ingest": "Ingest pipeline. Page metadata (file, page number) is stored with every page; the vectors "
                      "carry none.",
        "data": "Text questions come from MMLongBench-Doc {mmlb}: answerable, single-evidence-page questions on "
                "documents of at most 20 pages, two with chart/table/figure evidence and two pure-text. Image-only "
                "questions use the largest embedded picture on an evidence page as the query; text+image questions "
                "pair a figure question with that picture (Table 2).",
        "data_caption": "Documents and questions.",
        "design": "Each document is ingested once into its own case; every question is a turn that runs the three "
                  "methods concurrently with the same generator, prompt template and k. The whole set was run "
                  "{r} times; accuracy is taken from round 1 (temperature 0) and latency and tokens are medians over "
                  "all rounds.",
        "measures": "Hit@k is 1 when any gold page is among the top-k retrieved pages; MRR is the reciprocal rank of "
                    "the first gold page (0 if missed). Answers are scored with the official MMLongBench-Doc rules "
                    "{mmlb}: a judge model extracts a short answer, then integers must match, floats match within 1%, "
                    "strings use ANLS ≥ 0.5 {stvqa}, and lists are compared item by item. Image-only questions have "
                    "no reference answer and are scored on retrieval only.",
        "models_caption": "Models and access. The three H100 models are served with vLLM {vllm}.",
        "settings_caption": "Experimental settings.",
        "repro": "Everything runs with Docker Compose (rag-api, mcp, LiteLLM 1.113.5 and PostgreSQL). The goldset, "
                 "the evaluation and this report are produced by <code>python -m eval.goldset</code>, "
                 "<code>python -m eval.run_eval --rounds 3</code> and <code>python -m eval.report</code>. Dataset "
                 "PDFs are downloaded by script and not redistributed.",
        "h_results": "3 Results", "h_acc": "3.1 Retrieval and answers", "h_eff": "3.2 Latency and tokens",
        "acc_caption": "Accuracy by method and input type (round 1).",
        "fig_hit": "Hit@1 by input type.", "fig_mrr": "MRR by input type.",
        "fig_score": "Answer score by input type (image-only questions have no reference answer).",
        "eff_caption": "Efficiency by method (medians over all rounds).",
        "fig_lat": "Median latency per step (seconds).", "fig_tin": "Median input tokens per question.",
        "fig_tout": "Median output tokens per question.",
        "ingest_caption": "Ingest time per document (rendering, text extraction and indexing).",
        "h_disc": "4 Discussion",
        "disc_types": "By input type, the best Hit@1 was: {items}.",
        "disc_rrf": "Mixed RAG did not combine the strengths of both rankings. In {doc}, {n} of {total} pages have no "
                    "text layer. Those pages never appear in the text ranking, so under RRF a page found only by the "
                    "image ranking gets one term, 1/(k+r), while pages found by both rankings get two and outrank it. "
                    "On text+image questions mixed RAG reached Hit@1 {mix} against {image} for image RAG. Score-based "
                    "fusion, or giving pages missing from one ranking a neutral rank, would be the next thing to try.",
        "disc_cost": "Text RAG was the cheapest per question ({t_tok} input tokens, {t_time}) while image and mixed "
                     "RAG send page images to the generator ({i_tok} and {m_tok} input tokens).",
        "h_limits": "5 Limitations",
        "limits": "Each input type has only 3–4 questions from three documents, so no difference here is statistically "
                  "significant. Image questions were generated automatically and spot-checked by the same person who "
                  "built the system. Latency is end-to-end through remote APIs and depends on network and service "
                  "load. One generator and one embedding model per modality were tested. Retrieval is not "
                  "page-aware: a printed page number in a question does not guide it.",
        "disc_examples": "Worked examples, one question per input type (the appendix lists all): {items}.",
        "disc_pages": "Question {id} refers to “Page {n}” but the evidence is {pages}: printed page numbers differ "
                      "from PDF page order, and vectors carry no page numbers, so the reference does not guide "
                      "retrieval. Page metadata (file, page number) is stored and shown with every hit. Gold page: "
                      "{ranks}.",
        "pdf_page": "PDF page {p}", "rank": "rank {r}", "no_rank": "not in top 5", "sep": ", ",
        "h_concl": "6 Conclusion",
        "concl": "In this small personal experiment ({date}): {conclusion}{rrf}",
        "h_cite": "How to cite", "h_refs": "References", "h_app": "Appendix A. Per-question outcomes",
        "app_note": "Round 1. Bold = a gold page. Rank = position of the first gold page in the top 5.",
        "image_only": "(image only)", "doc": "Document", "pages": "Pages", "textless": "Pages without text",
        "questions": "Questions (text / image / text+image)", "model": "Model", "role": "Role", "access": "Access",
        "setting": "Setting", "value": "Value", "answer_score": "Answer score", "question": "Question",
        "gold": "Gold", "ingest": "Ingest", "total": "total", "tie": "tie",
    },
    "zh-TW": {
        "lang": "zh-Hant",
        "title": "文字、圖片，還是兩者？在上傳文件上比較文字 RAG、圖片 RAG 與混合 RAG",
        "byline": "MinKuanIsHere · 實驗執行日期 {date}（UTC）· Personal experiment report, not peer-reviewed（個人實驗報告，未經同儕審查）",
        "other": '<a href="report.html">English version</a>',
        "callout": "⚠ <b>Personal experiment（個人實驗）</b>— 這是以少量樣本進行的個人學習實驗，由同一人準備與執行，"
                   "不是正式服務，也未經同儕審查。",
        "abstract": "摘要（Abstract）",
        "abs": [("背景", "對上傳文件做檢索增強生成（RAG）時，通常檢索的是抽出的文字。以截圖檢索 {pixelrag} 可以保留文字抽取會遺失的圖表、表格與版面。"),
                ("目的", "比較文字 RAG、圖片 RAG 與混合 RAG（reciprocal rank fusion {rrf}）在文字題、圖片題與文字＋圖片題上的檢索準確度、答案品質、延遲與 token 成本。"),
                ("方法", "使用 MMLongBench-Doc {mmlb} 的 {d} 份英文 PDF、共 {n} 題（4 題文字題，另由證據頁產生 3 題純圖片題與 3 題文字＋圖片題），透過與展示平台相同的 HTTP API 提問。三種方法共用同一個生成模型、prompt 與 k；延遲取 {r} 輪中位數。"),
                ("結果", "{best}"),
                ("結論", "{conclusion}這些差異僅為觀察，不具統計顯著性。")],
        "conclusion": "在這個小樣本上，整體 Hit@1 最高的是 {best}（{score}），每題成本最低的是 {cheap}（輸入 {tokens} token）。",
        "rrf_clause": "單純的 RRF 融合在部分輸入類型上落後於最佳的單一方法；第 4 節說明原因是沒有文字層的頁面。",
        "and": " 與 ",
        "keywords": "<b>關鍵字：</b>檢索增強生成；多模態檢索；文件截圖；reciprocal rank fusion；評測",
        "best": "各輸入類型 Hit@1 最佳者：{items}。每題端到端時間中位數：{times}。",
        "h_intro": "1 Introduction（簡介）",
        "intro": "使用者上傳 PDF 並提問時，RAG 系統必須先找到正確的頁面才能回答。文字 RAG 對抽出的文字做 embedding，成本低，但看不到圖表，也看不到沒有文字層的頁面。圖片 RAG 以多模態模型對頁面截圖做 embedding {pixelrag}；混合 RAG 融合兩者的排名 {rrf}。本個人實驗想回答：哪種方法適合哪類問題、代價為何（Table 1）。",
        "rq_caption": "研究問題。",
        "rq": [("RQ1", "對文字題、圖片題與文字＋圖片題，各方法的檢索（Hit@k、MRR）與答案準確度為何？"),
               ("RQ2", "各方法在延遲與 token 上的成本為何？")],
        "h_methods": "2 Methods（方法）", "h_sys": "2.1 系統", "h_data": "2.2 資料集", "h_design": "2.3 設計與流程",
        "h_measures": "2.4 指標", "h_settings": "2.5 實驗設定", "h_repro": "2.6 軟體與可重現性",
        "sys": "系統如 Figure 1，三種方法在各步驟的差異如 Figure 2，ingest 流程如 Figure 3。PDF 以 PixelRAG {pixelrag} 渲染成每頁一張圖，並逐頁抽出文字。文字 chunk 以 bge-m3 {bgem3} 做 embedding，頁面圖片以多模態 embedding 模型處理，兩者分別存入每份文件自己的 FAISS 索引 {faiss}。文字 RAG 檢索 chunk 再對應到頁面；圖片 RAG 檢索頁面圖片（查詢圖片直接做 embedding）；混合 RAG 以 RRF {rrf} 融合兩份頁面排名。所有模型呼叫都經過 LiteLLM proxy {litellm}，記錄 token 與延遲。",
        "fig_arch": "系統架構。所有模型呼叫都經過 LiteLLM proxy。",
        "fig_methods": "三種方法的差異：每一步 embedding 與檢索的內容，以及使用的模型。",
        "fig_ingest": "Ingest 流程。每一頁都存有頁面 metadata（檔案、頁碼），但向量本身不含頁碼。",
        "data": "文字題取自 MMLongBench-Doc {mmlb}：可回答、證據只在單一頁、文件不超過 20 頁的題目，其中兩題證據為圖表、兩題為純文字。純圖片題以證據頁上最大的內嵌圖片作為查詢；文字＋圖片題將圖表題與該圖片配對（Table 2）。",
        "data_caption": "文件與題目。",
        "design": "每份文件只 ingest 一次，成為獨立的 case；每一題是一個 turn，三種方法以相同的生成模型、prompt 模板與 k 同時執行。整套題目共跑 {r} 輪；準確度取第 1 輪（temperature 0），延遲與 token 取所有輪次的中位數。",
        "measures": "Hit@k：前 k 個檢索頁中含任一正確頁即為 1；MRR：第一個正確頁排名的倒數（未命中為 0）。答案依 MMLongBench-Doc 官方規則評分 {mmlb}：先由評分模型抽出短答案，整數需相等、浮點數容許 1%、字串用 ANLS ≥ 0.5 {stvqa}、列表逐項比對。純圖片題沒有標準答案，只計檢索指標。",
        "models_caption": "模型與存取方式。三個 H100 模型以 vLLM {vllm} 提供服務。",
        "settings_caption": "實驗設定。",
        "repro": "全部以 Docker Compose 執行（rag-api、mcp、LiteLLM 1.113.5 與 PostgreSQL）。黃金集、評測與本報告分別由 <code>python -m eval.goldset</code>、<code>python -m eval.run_eval --rounds 3</code> 與 <code>python -m eval.report</code> 產生。資料集 PDF 以腳本下載，不重新散布。",
        "h_results": "3 Results（結果）", "h_acc": "3.1 檢索與答案", "h_eff": "3.2 延遲與 token",
        "acc_caption": "各方法與輸入類型的準確度（第 1 輪）。",
        "fig_hit": "各輸入類型的 Hit@1。", "fig_mrr": "各輸入類型的 MRR。",
        "fig_score": "各輸入類型的答案分數（純圖片題沒有標準答案）。",
        "eff_caption": "各方法的效率（所有輪次中位數）。",
        "fig_lat": "各步驟延遲中位數（秒）。", "fig_tin": "每題輸入 token 中位數。", "fig_tout": "每題輸出 token 中位數。",
        "ingest_caption": "每份文件的 ingest 時間（渲染、抽字與建索引）。",
        "h_disc": "4 Discussion（討論）",
        "disc_types": "依輸入類型，Hit@1 最佳者為：{items}。",
        "disc_rrf": "混合 RAG 沒有結合兩份排名的優點。在 {doc} 中，{total} 頁裡有 {n} 頁沒有文字層。這些頁面不會出現在文字排名中，因此在 RRF 下，只被圖片排名找到的頁面只得到一項分數 1/(k+r)，而兩份排名都有的頁面得到兩項，排名就超過它。在文字＋圖片題上，混合 RAG 的 Hit@1 為 {mix}，圖片 RAG 為 {image}。下一步可嘗試以分數融合，或讓某份排名缺少的頁面以中性排名參與計算。",
        "disc_cost": "文字 RAG 每題成本最低（輸入 {t_tok} token、{t_time}），圖片與混合 RAG 會把頁面圖片送進生成模型（輸入 {i_tok} 與 {m_tok} token）。",
        "h_limits": "5 Limitations（限制）",
        "limits": "每種輸入類型只有 3～4 題、來自三份文件，因此這裡的差異都不具統計顯著性。圖片題為自動產生，並由建置系統的同一人抽查。延遲為經由遠端 API 的端到端時間，受網路與服務負載影響。每種模態只測試了一個生成模型與一個 embedding 模型。檢索不會參考頁碼：題目中的印刷頁碼不會引導檢索。",
        "disc_examples": "實例（每種輸入類型一題，完整列表見附錄）：{items}。",
        "disc_pages": "第 {id} 題提到「Page {n}」，但證據在 {pages}：印刷頁碼與 PDF 頁序不同，而向量不含頁碼，所以這個頁碼不會引導檢索。每個檢索結果都存有並顯示頁面 metadata（檔案、頁碼）。正確頁排名：{ranks}。",
        "pdf_page": "PDF 第 {p} 頁", "rank": "第 {r} 名", "no_rank": "不在前 5 名", "sep": "、",
        "h_concl": "6 Conclusion（結論）",
        "concl": "在這個小型個人實驗中（{date}）：{conclusion}{rrf}",
        "h_cite": "How to cite（引用方式）", "h_refs": "References（參考文獻）",
        "h_app": "Appendix A. 逐題結果",
        "app_note": "第 1 輪。粗體 = 正確頁。Rank = 第一個正確頁在前 5 名中的位置。",
        "image_only": "（純圖片）", "doc": "文件", "pages": "頁數", "textless": "無文字頁", "questions": "題數（文字 / 圖片 / 文字＋圖片）",
        "model": "模型", "role": "用途", "access": "存取方式", "setting": "設定", "value": "值",
        "answer_score": "答案分數", "question": "問題", "gold": "正確頁", "ingest": "Ingest", "total": "總計", "tie": "並列",
    },
}
METHOD_NAMES = {"text": "Text RAG", "image": "Image RAG", "mix": "Mixed RAG"}


def hit_at_k(ranked: list[int], gold: list[int], k: int) -> int:
    return int(any(p in gold for p in ranked[:k]))


def mrr(ranked: list[int], gold: list[int]) -> float:
    return next((1.0 / i for i, p in enumerate(ranked, 1) if p in gold), 0.0)


def _s(ms: float) -> str:
    return f"{ms / 1000:.1f}s"


def _f(x) -> str:
    return "—" if x is None else f"{x:.2f}"


class _Doc:
    """Numbered tables, figures and citations for one report."""

    def __init__(self):
        self.tables = self.figures = 0
        self.ref_no = {r["key"]: i for i, r in enumerate(REFERENCES, 1)}

    def cite(self, key: str) -> str:
        return f'[<a href="#ref-{key}">{self.ref_no[key]}</a>]'

    def fill(self, text: str, **values) -> str:
        cites = {r["key"]: self.cite(r["key"]) for r in REFERENCES}
        return text.format(mmlb=cites["mmlongbench"], **{k: v for k, v in cites.items() if k != "mmlongbench"},
                           **values)

    def table(self, caption: str, head: list[str], rows: list[list[str]]) -> str:
        self.tables += 1
        th = "".join(f"<th>{h}</th>" for h in head)
        body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
        return f"<p class=cap><b>Table {self.tables}.</b> {caption}</p><table><tr>{th}</tr>{body}</table>"

    def figure(self, caption: str, svg: str) -> str:
        self.figures += 1
        return f"<figure>{svg}<figcaption><b>Figure {self.figures}.</b> {caption}</figcaption></figure>"


def _accuracy(first: list[dict], gold: dict) -> dict:
    acc = {}
    for m in METHODS:
        for t in INPUT_TYPES:
            rows = [r for r in first if r["method"] == m and r["input_type"] == t]
            if not rows:
                continue
            g = lambda r: gold[r["id"]]["gold_pages"]  # noqa: E731
            scores = [r["score"] for r in rows if r.get("score") is not None]
            acc[(m, t)] = {"hit": [mean(hit_at_k(r["ranked_page_nos"], g(r), k) for r in rows) for k in (1, 3, 5)],
                           "mrr": mean(mrr(r["ranked_page_nos"], g(r)) for r in rows),
                           "score": mean(scores) if scores else None, "n": len(rows)}
    return acc


def build_report(results: list[dict], gold: dict[str, dict], ingest_ms: dict[str, int],
                 textless: dict[str, tuple[int, int]] | None = None, lang: str = "en", run_date: str = "",
                 models: list[ModelSpec] | None = None) -> str:
    t, d = T[lang], _Doc()
    models = models if models is not None else model_specs()
    textless = textless or {}
    first = [r for r in results if r["round"] == 1]
    rounds = len({r["round"] for r in results})
    acc = _accuracy(first, gold)
    types = [x for x in INPUT_TYPES if any((m, x) in acc for m in METHODS)]

    def best(x: str) -> str:
        top = max(acc[(m, x)]["hit"][0] for m in METHODS if (m, x) in acc)
        winners = [METHOD_NAMES[m] for m in METHODS if (m, x) in acc and acc[(m, x)]["hit"][0] == top]
        return f"{x} — {' / '.join(winners)} ({top:.2f}{', ' + t['tie'] if len(winners) > 1 else ''})"

    per_method = {m: [r for r in results if r["method"] == m] for m in METHODS}
    med = lambda m, key: median(r[key] for r in per_method[m]) if per_method[m] else 0  # noqa: E731
    best_items = "; ".join(best(x) for x in types)
    times = ", ".join(f"{METHOD_NAMES[m]} {_s(med(m, 'total_ms'))}" for m in METHODS if per_method[m])
    docs = list(dict.fromkeys(g["doc_id"] for g in gold.values()))

    # --- tables and figures ----------------------------------------------------------------------
    rq = d.table(t["rq_caption"], ["", t["question"]], [[a, b] for a, b in t["rq"]])
    data_rows = []
    for doc in docs:
        counts = [sum(1 for g in gold.values() if g["doc_id"] == doc and g["input_type"] == x) for x in INPUT_TYPES]
        n_less, total = textless.get(doc, (None, None))
        data_rows.append([html.escape(doc), str(total or "—"), "—" if n_less is None else f"{n_less} / {total}",
                          " / ".join(map(str, counts))])
    data_table = d.table(t["data_caption"], [t["doc"], t["pages"], t["textless"], t["questions"]], data_rows)
    models_table = d.table(d.fill(t["models_caption"]), [t["model"], t["role"], t["access"]],
                           [[html.escape(s.display), s.role, s.access] for s in models])
    settings_table = d.table(t["settings_caption"], [t["setting"], t["value"]], [list(r) for r in SETTINGS])
    acc_table = d.table(t["acc_caption"], ["method", "input", "Hit@1", "Hit@3", "Hit@5", "MRR", t["answer_score"], "n"],
                        [[m, x, *(_f(h) for h in a["hit"]), _f(a["mrr"]), _f(a["score"]), str(a["n"])]
                         for (m, x), a in acc.items()])
    steps = [s for s in STEP_ORDER if any(s in r["step_ms"] for r in results)]
    step_med = {m: {s: (median(r["step_ms"][s] for r in per_method[m] if s in r["step_ms"])
                        if any(s in r["step_ms"] for r in per_method[m]) else None) for s in steps} for m in METHODS}
    eff_table = d.table(t["eff_caption"], ["method", *steps, t["total"], "tokens in", "tokens out", "LLM calls"],
                        [[m, *(_s(step_med[m][s]) if step_med[m][s] is not None else "—" for s in steps),
                          _s(med(m, "total_ms")), f"{med(m, 'tokens_in'):.0f}", f"{med(m, 'tokens_out'):.0f}",
                          f"{med(m, 'llm_calls'):.0f}"] for m in METHODS if per_method[m]])
    ingest_table = d.table(t["ingest_caption"], [t["doc"], t["ingest"]],
                           [[html.escape(doc), _s(ms)] for doc, ms in ingest_ms.items()])

    def series(key, idx=None):
        return {m: [(acc[(m, x)][key][idx] if idx is not None else acc[(m, x)][key]) if (m, x) in acc else None
                    for x in types] for m in METHODS}

    fig_arch = d.figure(t["fig_arch"], figures.system_svg())
    fig_methods = d.figure(t["fig_methods"], figures.methods_svg(models))
    fig_ingest = d.figure(t["fig_ingest"], figures.ingest_svg())
    fig_hit = d.figure(t["fig_hit"], figures.bar_chart(types, series("hit", 0), y_label="Hit@1", y_max=1.0))
    fig_mrr = d.figure(t["fig_mrr"], figures.bar_chart(types, series("mrr"), y_label="MRR", y_max=1.0))
    fig_score = d.figure(t["fig_score"], figures.bar_chart(types, series("score"), y_label="Answer score", y_max=1.0))
    fig_lat = d.figure(t["fig_lat"], figures.bar_chart(
        steps, {m: [None if step_med[m][s] is None else step_med[m][s] / 1000 for s in steps] for m in METHODS},
        y_label="seconds", fmt="{:.1f}"))
    fig_tin = d.figure(t["fig_tin"], figures.bar_chart(["tokens in"], {m: [med(m, "tokens_in")] for m in METHODS},
                                                        y_label="tokens", fmt="{:.0f}", width=420))
    fig_tout = d.figure(t["fig_tout"], figures.bar_chart(["tokens out"], {m: [med(m, "tokens_out")] for m in METHODS},
                                                          y_label="tokens", fmt="{:.0f}", width=420))

    app_rows = []
    for gid, g in gold.items():
        cells = []
        for m in METHODS:
            r = next((r for r in first if r["id"] == gid and r["method"] == m), None)
            if r is None:
                cells.append("—")
                continue
            rank = next((i for i, p in enumerate(r["ranked_page_nos"][:5], 1) if p in g["gold_pages"]), None)
            pages = " ".join(f"<b>p.{p}</b>" if p in g["gold_pages"] else f"p.{p}" for p in r["ranked_page_nos"][:5])
            score = "" if r.get("score") is None else f" · score {r['score']:.2f}"
            cells.append(f"{pages}<br><small>rank {rank or '—'}{score}</small>")
        app_rows.append([gid, g["input_type"], html.escape(g.get("question") or t["image_only"]),
                         " ".join(f"p.{p}" for p in g["gold_pages"]), *cells])
    app_table = d.table(t["app_note"], ["id", "input", t["question"], t["gold"], *METHODS], app_rows)

    # --- conclusions and the RRF finding, chosen from the data -------------------------------------
    overall = {m: mean(hit_at_k(r["ranked_page_nos"], gold[r["id"]]["gold_pages"], 1)
                       for r in first if r["method"] == m) for m in METHODS if any(r["method"] == m for r in first)}
    top = max(overall.values()) if overall else 0.0
    cheap = min((m for m in METHODS if per_method[m]), key=lambda m: med(m, "tokens_in"), default="text")
    conclusion = t["conclusion"].format(
        best=t["and"].join(METHOD_NAMES[m] for m in METHODS if overall.get(m) == top), score=f"{top:.2f}",
        cheap=METHOD_NAMES[cheap], tokens=f"{med(cheap, 'tokens_in'):.0f}")
    rrf = findings.rrf_finding(results, gold, textless)
    rrf_text = d.fill(t["disc_rrf"], doc=html.escape(rrf["doc"]), n=rrf["n"], total=rrf["total"], mix=_f(rrf["mix"]),
                      image=_f(rrf["image"])) if rrf else ""
    rrf_clause = t["rrf_clause"] if rrf_text else ""

    def pages(ps: list[int]) -> str:
        return t["sep"].join(t["pdf_page"].format(p=p) for p in ps)

    def ranks(by_method: dict) -> str:
        return t["sep"].join(f"{METHOD_NAMES[m]} " + (t["rank"].format(r=by_method[m]) if by_method[m] else t["no_rank"])
                             for m in METHODS if m in by_method)

    examples = findings.worked_examples(results, gold)
    examples_text = t["disc_examples"].format(items="; ".join(
        f"{html.escape(e['id'])} ({e['input_type']}, {pages(e['gold_pages'])}): "
        f"{ranks({m: r['rank'] for m, r in e['methods'].items()})}" for e in examples)) if examples else ""
    pages_text = "".join(f"<p>{t['disc_pages'].format(id=html.escape(p['id']), n=p['mentioned'], pages=pages(p['gold_pages']), ranks=ranks(p['ranks']))}</p>"
                         for p in findings.page_reference_mismatches(results, gold))
    cost_text = t["disc_cost"].format(t_tok=f"{med('text', 'tokens_in'):.0f}", t_time=_s(med("text", "total_ms")),
                                      i_tok=f"{med('image', 'tokens_in'):.0f}", m_tok=f"{med('mix', 'tokens_in'):.0f}")

    abstract = "".join(f"<p><b>{k}.</b> {d.fill(v, n=len(gold), d=len(docs), r=rounds, conclusion=conclusion + rrf_clause, best=t['best'].format(items=best_items, times=times))}</p>"
                       for k, v in t["abs"])
    refs = "".join(f'<li id="ref-{r["key"]}">{r["text"]} <a href="{r["url"]}">{r["url"]}</a></li>' for r in REFERENCES)
    return f"""<!doctype html><html lang="{t['lang']}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{t['title']}</title>
<style>
body{{font:16px/1.65 Georgia,'Noto Serif TC','Times New Roman',serif;color:#1d2330;max-width:880px;margin:32px auto;padding:0 20px;background:#fff}}
h1{{font-size:26px;line-height:1.3;margin:0 0 8px}}h2{{font-size:20px;margin:32px 0 8px;border-bottom:1px solid #e1e4ea;padding-bottom:4px}}
h3{{font-size:17px;margin:20px 0 6px}}.byline{{color:#5a6478;font-size:14px}}.callout{{background:#fff7e6;border:1px solid #f2c26b;border-radius:6px;padding:10px 14px;margin:16px 0}}
.abstract{{background:#f6f7f9;border-radius:6px;padding:4px 16px}}table{{border-collapse:collapse;margin:4px 0 20px;font:13.5px/1.45 'Segoe UI','Noto Sans TC',Helvetica,Arial,sans-serif}}
td,th{{border:1px solid #d5d9e1;padding:4px 8px;vertical-align:top;text-align:left}}th{{background:#eef1f6}}
.cap{{margin:16px 0 4px;font-size:14px}}figure{{margin:16px 0 20px}}figure svg{{max-width:100%;height:auto}}
figcaption{{font-size:14px;color:#3a4252;margin-top:4px}}code,pre{{font:13px ui-monospace,Menlo,monospace;background:#f6f7f9}}pre{{padding:10px;overflow:auto}}
ol.refs li{{margin-bottom:6px;font-size:14px}}a{{color:#1f5fb0}}td b{{color:#0b7a3e}}
</style></head><body>
<h1>{t['title']}</h1>
<p class="byline">{t['byline'].format(date=html.escape(run_date))} · {t['other']}</p>
<div class="callout">{t['callout']}</div>
<h2>{t['abstract']}</h2><div class="abstract">{abstract}<p>{t['keywords']}</p></div>
<h2>{t['h_intro']}</h2><p>{d.fill(t['intro'])}</p>{rq}
<h2>{t['h_methods']}</h2>
<h3>{t['h_sys']}</h3><p>{d.fill(t['sys'])}</p>{fig_arch}{fig_methods}{fig_ingest}
<h3>{t['h_data']}</h3><p>{d.fill(t['data'])}</p>{data_table}
<h3>{t['h_design']}</h3><p>{t['design'].format(r=rounds)}</p>
<h3>{t['h_measures']}</h3><p>{d.fill(t['measures'])}</p>
<h3>{t['h_settings']}</h3>{models_table}{settings_table}
<h3>{t['h_repro']}</h3><p>{t['repro']}</p>
<h2>{t['h_results']}</h2>
<h3>{t['h_acc']}</h3>{acc_table}{fig_hit}{fig_mrr}{fig_score}
<h3>{t['h_eff']}</h3>{eff_table}{fig_lat}{fig_tin}{fig_tout}{ingest_table}
<h2>{t['h_disc']}</h2><p>{t['disc_types'].format(items=best_items)}</p><p>{rrf_text}</p><p>{cost_text}</p><p>{examples_text}</p>{pages_text}
<h2>{t['h_limits']}</h2><p>{t['limits']}</p>
<h2>{t['h_concl']}</h2><p>{t['concl'].format(date=html.escape(run_date), conclusion=conclusion, rrf=rrf_clause)}</p>
<h2>{t['h_cite']}</h2><pre>{html.escape(BIBTEX)}</pre>
<h2>{t['h_refs']}</h2><ol class="refs">{refs}</ol>
<h2>{t['h_app']}</h2>{app_table}
</body></html>"""


def textless_pages(db_path: Path, results: list[dict], gold: dict) -> dict[str, tuple[int, int]]:
    """Per document: (pages with no text chunk, total pages), from the evaluation cases in the platform DB."""
    if not db_path.exists():
        return {}
    case_of = {}
    for r in results:
        case_of.setdefault(gold[r["id"]]["doc_id"], r["case_id"])
    db = sqlite3.connect(db_path)
    out = {}
    for doc, case_id in case_of.items():
        total = db.execute("SELECT COUNT(*) FROM pages WHERE case_id=?", (case_id,)).fetchone()[0]
        with_text = db.execute("SELECT COUNT(DISTINCT page_id) FROM chunks WHERE case_id=?", (case_id,)).fetchone()[0]
        if total:
            out[doc] = (total - with_text, total)
    return out


def main() -> None:
    gold = {r["id"]: r for r in map(json.loads, (OUT / "goldset.jsonl").read_text().splitlines())}
    results_path = OUT / "results.jsonl"
    results = [json.loads(line) for line in results_path.read_text().splitlines()]
    ingest_ms = json.loads((OUT / "ingest.json").read_text())
    run_date = datetime.fromtimestamp(results_path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d")
    textless = textless_pages(DB, results, gold)
    for lang, name in (("en", "report.html"), ("zh-TW", "report.zh-TW.html")):
        (OUT / name).write_text(build_report(results, gold, ingest_ms, textless, lang, run_date))
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
