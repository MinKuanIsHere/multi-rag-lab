"""results.jsonl + goldset.jsonl -> an academic-style report (English and Traditional Chinese).

Run inside docker: python -m eval.report
"""
import html
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median, quantiles

from rag_api.config import TEXTLESS_CHARS
from rag_api.models import ModelSpec, model_specs

from . import figures, findings
from .references import BIBTEX, REFERENCES

OUT = Path("data/eval")
PUBLISH = Path("docs")
DB = Path("data/rag.db")
METHODS = ("text", "image", "mix")
INPUT_TYPES = ("text", "image", "text+image")
STEP_ORDER = ("caption", "embed_query", "retrieve", "rerank", "generate")
UI_BASE = "http://localhost:8000"

# Experimental settings, mirrored from rag_api/config.py and litellm/config.yaml.
SETTINGS = [
    ("Pages retrieved per method (for Hit@k / MRR)", "5"), ("Pages sent to the generator (k)", "3"),
    ("Text chunk size / overlap", "800 / 100 characters"), ("PDF render resolution", "200 DPI, one JPEG per page"),
    ("Generation temperature", "0 (thinking disabled)"), ("RRF constant k", "60"),
    ("Mixed RAG candidates per ranking", "20 pages"), ("Rounds", "3 (accuracy from round 1, latency medians over all)"),
    ("Rerank", "10 candidates per method, one listwise call to the generator model; page images at 768 px"),
    ("No text layer (fusion)", "fewer than 50 characters of page text"),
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
                              "latency and token cost, and to measure what page references and a listwise rerank "
                              "add to each."),
                ("Methods", "{n} questions on {d} English PDFs from MMLongBench-Doc {mmlb} (per document: text "
                            "questions, the same chart questions with their evidence image attached, and image-only "
                            "queries cut from other pages) were asked through the same HTTP API as the demo "
                            "platform. All three methods share one generator, reranker, prompt and k; latency is the "
                            "median of {r} rounds."),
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
               ("RQ2", "What does each method cost in latency and tokens?"),
               ("RQ3", "How much do page references and a listwise rerank change each method's retrieval?")],
        "h_methods": "2 Methods", "h_sys": "2.1 Retrieval methods", "h_impl": "2.2 Implementation",
        "h_data": "2.3 Dataset", "h_design": "2.4 Design and procedure", "h_measures": "2.5 Measures",
        "h_settings": "2.6 Experimental settings", "h_repro": "2.7 Software and reproducibility",
        "sys": "Figure 1 shows the retrieval pipeline. Offline, PDFs are rendered to one image per page with PixelRAG "
               "{pixelrag} and their text is extracted per page. Text chunks are embedded with bge-m3 {bgem3}, page "
               "images with a multimodal embedding model, and both are stored in per-document FAISS indices "
               "{faiss}. Online, each method searches only its own index whatever the input type (Table 2): text "
               "RAG searches chunks and maps them to pages; image RAG searches page images (query images are "
               "embedded directly); mixed RAG fuses both page rankings with RRF {rrf}, imputing the text rank of a "
               "page without a text layer from its image rank. Each method retrieves 10 candidate pages; pages the "
               "question names (\u201cpage 5\u201d, by PDF page number or the printed number in the page header or "
               "footer) join the candidates; the generator model then reranks them in one listwise call, seeing only "
               "that method's evidence (page text, page images, or both), and the top 3 go to the generator.",
        "impl": "Figure 2 shows the implementation. A FastAPI service runs the ingest tools, the three pipelines and "
                "the per-case storage (SQLite, FAISS, page images), and streams every step to the web UI. Every model "
                "call goes through a LiteLLM proxy {litellm}, which records tokens and latency; Table 3 lists the "
                "models.",
        "fig_arch": "System architecture: the tools inside rag-api and the models behind the LiteLLM proxy. Every "
                    "model call passes through LiteLLM, which logs tokens and latency.",
        "fig_pipeline": "Retrieval pipeline. Offline, every upload becomes a text index and an image index. Online, "
                        "text RAG searches only the text index, image RAG only the image index and mixed RAG both, "
                        "whatever the input type; each then adds pages named in the question, reranks and answers.",
        "input_caption": "What each method embeds and searches for each input type.",
        "input_head": ["", "text", "image", "text + image"],
        "input_rows": [
            ["Text RAG (text index)", "question → text embedding", "caption of the image (generator) → text "
             "embedding; the image never reaches the text index", "question + caption → text embedding"],
            ["Image RAG (image index)", "question → multimodal embedding, compared with page images",
             "image → multimodal embedding", "question and image → one multimodal embedding"],
            ["Mixed RAG (both indexes)", "both of the above, fused by RRF", "caption for the text side, image for "
             "the image side, fused", "both of the above, fused by RRF"],
        ],
        "data": "Questions come from MMLongBench-Doc {mmlb}: answerable, single-evidence-page questions on "
                "documents of at most 60 pages. Per document: four text questions (three with chart, table or figure "
                "evidence and one pure-text where available); the three visual ones again with the largest embedded "
                "picture of their evidence page attached (text+image, paired with their text twin); and three "
                "image-only queries cut from other pages, whose reference answer is the page number (Table 4).",
        "data_caption": "Documents, questions and ingest. A page without a text layer has fewer than 50 characters of "
                        "extractable text (for example a slide exported as an image); ingest covers rendering, text "
                        "extraction and indexing.",
        "design": "Each document is ingested once into its own case; every question is a turn that runs the three "
                  "methods concurrently with the same generator, prompt template and k. The whole set was run "
                  "{r} times; accuracy is taken from round 1 (temperature 0) and latency and tokens are medians over "
                  "all rounds.",
        "measures": "Hit@k is 1 when any gold page is among the top-k retrieved pages; MRR is the reciprocal rank of "
                    "the first gold page (0 if missed). Answers are scored with the official MMLongBench-Doc rules "
                    "{mmlb}: a judge model extracts a short answer, then integers must match, floats match within 1%, "
                    "strings use ANLS ≥ 0.5 {stvqa}, and lists are compared item by item. Image-only questions ask "
                    "which page shows the image; the answer is scored as an integer against the gold PDF page.",
        "models_caption": "Models and access. The three H100 models are served with vLLM {vllm}.",
        "settings_caption": "Experimental settings.",
        "repro": "Everything runs with Docker Compose (rag-api, mcp, LiteLLM 1.113.5 and PostgreSQL). The goldset, "
                 "the evaluation and this report are produced by <code>python -m eval.goldset</code>, "
                 "<code>python -m eval.run_eval --rounds 3</code> and <code>python -m eval.report</code>. Dataset "
                 "PDFs are downloaded by script and not redistributed.",
        "h_results": "3 Results", "h_acc": "3.1 Retrieval and answers", "h_eff": "3.2 Cost: time, model calls and tokens",
        "h_appb": "Appendix B. Supplementary figures",
        "fig_overview": "Retrieval (Hit@1, MRR) and answer accuracy by input type and method (round 1).",
        "desc_overview": "Overall, {items}. For every method the answer score stays below Hit@1: finding the page is "
                         "necessary, not sufficient.",
        "fig_link": "Answer score when the gold page reached the generator (it was among the top 3 pages) and when "
                    "it did not (round 1).",
        "desc_link": "When the gold page reached the generator, answer scores were {inside}; when it did not, "
                     "{outside}. Retrieval caps answering, and once the page is there the generator decides.",
        "fig_offon": "Offline cost per page (left: the ingest parts each method needs, median over documents) and "
                     "online time per question (right: median per step over the questions each method ran; the "
                     "bar total is the sum of step medians, slightly below the median total time).",
        "desc_offon": "Offline, text RAG needs {text_off} s per page (text extraction and the text index), image RAG "
                      "{image_off} s (rendering and the image index), mixed RAG {mix_off} s (all four). Online, a "
                      "question takes {online}, mostly rerank and answer generation.",
        "desc_offon_online": "Online, a question takes {online}, mostly rerank and answer generation. Offline cost "
                             "per ingest step was not recorded for this run.",
        "fig_calls": "Model calls per question (left: chat vs embedding) and input and output tokens per question "
                     "(right); medians over the questions each method ran.",
        "desc_calls": "Chat calls per question: {chat}; embedding calls: {emb}. Input tokens dominate the cost: "
                      "{tokens}, while answers stay under {out_max} output tokens.",
        "fig_costacc": "Accuracy against cost: median input tokens per question (line: middle half of questions), "
                       "Hit@1 (filled) and answer score (hollow) over all questions.",
        "desc_costacc": "{items}.",
        "desc_stage": "Rerank gives the largest gain for every method ({rerank}).",
        "desc_stage_fusion": " Before rerank, the fusion fix lifts mixed RAG from {plain} to {fused}.",
        "acc_caption": "Accuracy by method and input type (round 1).",
        "limits_v4": "Pages a question names are put first among the candidates; when a rerank reply cannot be "
                     "parsed, that order is kept, so in that case the rule, not the reranker, decides which page "
                     "leads, and the page-reference stage itself can lower Hit@1 before rerank. The rerank fallback "
                     "counts only replies with no readable JSON ranking; a reply with an empty or non-numeric "
                     "ranking also keeps the previous order but is not counted.",
        "eff_caption": "Efficiency by method: medians over all rounds, counting only questions the method ran (n); "
                       "text RAG does not run on a document without a text layer.",
        "calls_caption": "What the model calls are (per question; chat and embedding calls through LiteLLM).",
        "calls_head": ["method", "text question", "with a query image", "calls"],
        "calls_rows": [["Text RAG", "3", "4", "caption (image only) · text embedding · rerank · answer"],
                       ["Image RAG", "3", "3", "multimodal embedding · rerank · answer"],
                       ["Mixed RAG", "4", "5", "caption (image only) · text embedding · multimodal embedding · rerank · "
                                        "answer (one call fewer when the document has no text layer)"]],
        "fig_time": "Time per question by input type (all rounds, runs only): each dot is a question, the star the "
                    "median.",
        "fig_tin": "Input tokens per question by input type (all rounds, runs only).",
        "h_disc": "4 Discussion",
        "disc_types": "By input type, the best Hit@1 was: {items}.",
        "disc_rrf": "Mixed RAG did not combine the strengths of both rankings. In {doc}, {n} of {total} pages have no "
                    "text layer. Those pages never appear in the text ranking, so under RRF a page found only by the "
                    "image ranking gets one term, 1/(k+r), while pages found by both rankings get two and outrank it. "
                    "On text+image questions mixed RAG reached Hit@1 {mix} against {image} for image RAG. Score-based "
                    "fusion, or giving pages missing from one ranking a neutral rank, would be the next thing to try.",
        "disc_cost": "Text RAG used the fewest input tokens per question ({t_tok}); image and mixed RAG send page "
                     "images to the reranker and generator ({i_tok} and {m_tok}). Time per question was similar "
                     "({times}), because rerank and answer generation dominate for every method.",
        "h_limits": "5 Limitations",
        "limits": "With {per_type} questions per input type from {d} documents, small differences are not "
                  "statistically significant. Image questions were generated automatically and spot-checked by the "
                  "same person who built the system. Latency is end-to-end through remote APIs and depends on network "
                  "and service load. One generator and one embedding model per modality were tested. The reranker "
                  "is the generator model itself, not an independent reranker, and a listwise rerank is sensitive to "
                  "the prompt and to candidate order. Printed page numbers are read with a heuristic from header and "
                  "footer text. Text+image questions are the text questions with an image attached, so the two input "
                  "types are not independent.",
        "h_stage": "3.3 Where the gains come from",
        "fig_pair_out": "Does the image help? Question pairs whose answer score got better, stayed the same or got "
                        "worse when the evidence image was attached (round 1).",
        "stage_caption": "Hit@1 by retrieval stage (round 1); plain RRF is mixed RAG before the fusion fix.",
        "fig_stage": "Hit@1 after each retrieval stage (round 1).",
        "fig_curve": "Hit@k for k = 1–5 after rerank.",
        "fig_doc": "Hit@1 per document and method.",
        "fig_buckets": "Where the gold page ranked after rerank (questions).",
        "disc_rerank": "Rerank changed Hit@1 (after page references → after rerank): {items}. It cost a median "
                       "{costs} per question; {fallbacks} of {total} rerank replies could not be parsed and kept the "
                       "retrieval order.",
        "disc_pageref": "{q} question named a page. Page references changed Hit@1 (after retrieval → after page "
                        "references, all questions): {items}.",
        "disc_pageref_n": "{q} questions named a page. Page references changed Hit@1 (after retrieval → after page "
                          "references, all questions): {items}.",
        "disc_pageref_sub": "On those questions alone, the referenced pages held the gold page in {gold_in} of {q} "
                            "cases, and Hit@1 went (after retrieval → after page references → after rerank): {items}. "
                            "The rule only adds candidates; whether the gold page then comes first depends on a "
                            "reranker that can tell the candidates apart.",
        "disc_textless": "{k} of {d} documents ({docs}) have no text layer, so text RAG returned no pages for their "
                         "{q} questions. On the other documents, Hit@1 after rerank was: {items}.",
        "disc_fusion": "Fusion: mixed RAG's Hit@1 after retrieval was {plain} with plain RRF and {fused} when pages "
                       "without a text layer keep their image rank.",
        "disc_pairs": "Attaching the evidence image to the same question changed Hit@1 {hits} and answer score "
                      "{scores} (text → text+image).",
        "disc_examples": "Worked examples, one question per input type (the appendix lists all): {items}.",
        "disc_pages": "Question {id} refers to “Page {n}” but the evidence is {pages}: printed page numbers differ "
                      "from PDF page order (for example on a two-page spread). Vectors carry no page numbers, so only "
                      "the page-reference rule can use it: it adds both the PDF page and pages printed with that "
                      "number to the candidates. Gold page after rerank: {ranks}.",
        "pdf_page": "PDF page {p}", "rank": "rank {r}", "no_rank": "not in top 5", "sep": ", ",
        "h_concl": "6 Conclusion",
        "concl": "Personal experiment, run on {date}. {conclusion}{rrf}",
        "types": {"text": "text", "image": "image", "text+image": "text+image"},
        "best_item": "{x} — {w} ({score})", "item_sep": "; ", "space": " ", "tie_sep": ", ",
        "costacc_item": "{m}: {x} tokens for overall Hit@1 {h} (all {n} questions) and answer score {a}",
        "method": "method", "input": "input", "tokens_in": "tokens in", "tokens_out": "tokens out",
        "calls": "model calls", "settings_rows": SETTINGS,
        "roles": {},
        "h_cite": "How to cite", "h_refs": "References", "h_app": "Appendix A. Per-question outcomes",
        "app_note": "Round 1. Bold = a gold page. Rank = position of the first gold page in the top 5.",
        "image_only": "(image only)", "doc": "Document", "pages": "Pages", "format": "Format", "size": "Size",
        "textless": "Pages without a text layer", "runs": "n",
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
                ("目的", "比較文字 RAG、圖片 RAG 與混合 RAG（reciprocal rank fusion {rrf}）在文字題、圖片題與文字＋圖片題上的檢索準確度、答案品質、延遲與 token 成本，並量測頁碼感知與 listwise rerank 對各方法的影響。"),
                ("方法", "使用 MMLongBench-Doc {mmlb} 的 {d} 份英文 PDF、共 {n} 題（每份文件：文字題、附上證據頁圖片的同一批圖表題，以及從其他頁面截取的純圖片題），透過與展示平台相同的 HTTP API 提問。三種方法共用同一個生成模型、reranker、prompt 與 k；延遲取 {r} 輪中位數。"),
                ("結果", "{best}"),
                ("結論", "{conclusion}這些差異僅為觀察，不具統計顯著性。")],
        "conclusion": "在這個小樣本上，整體 Hit@1 最高的是 {best}（{score}），每題成本最低的是 {cheap}（輸入 {tokens} token）。",
        "rrf_clause": "單純的 RRF 融合在部分輸入類型上落後於最佳的單一方法；第 4 節說明原因是沒有文字層的頁面。",
        "and": " 與 ",
        "keywords": "<b>關鍵字：</b>檢索增強生成；多模態檢索；文件截圖；reciprocal rank fusion；評測",
        "best": "各輸入類型 Hit@1 最佳者為{items}。每題端到端時間中位數：{times}。",
        "h_intro": "1 Introduction（簡介）",
        "intro": "使用者上傳 PDF 並提問時，RAG 系統必須先找到正確的頁面才能回答。文字 RAG 對抽出的文字做 embedding，成本低，但看不到圖表，也看不到沒有文字層的頁面。圖片 RAG 以多模態模型對頁面截圖做 embedding {pixelrag}；混合 RAG 融合兩者的排名 {rrf}。本個人實驗想回答：哪種方法適合哪類問題、代價為何（Table 1）。",
        "rq_caption": "研究問題。",
        "rq": [("RQ1", "對文字題、圖片題與文字＋圖片題，各方法的檢索（Hit@k、MRR）與答案準確度為何？"),
               ("RQ2", "各方法在延遲與 token 上的成本為何？"),
               ("RQ3", "頁碼感知與 listwise rerank 分別讓各方法的檢索改變多少？")],
        "h_methods": "2 Methods（方法）", "h_sys": "2.1 檢索方法", "h_impl": "2.2 實作", "h_data": "2.3 資料集",
        "h_design": "2.4 設計與流程", "h_measures": "2.5 指標", "h_settings": "2.6 實驗設定", "h_repro": "2.7 軟體與可重現性",
        "impl": "實作如 Figure 2。一個 FastAPI 服務執行 ingest 工具、三種流程與每個 case 的儲存（SQLite、FAISS、頁面圖片），並把每個步驟串流到網頁介面。所有模型呼叫都經過 LiteLLM proxy {litellm}，記錄 token 與延遲；使用的模型列於 Table 3。",
        "sys": "檢索流程如 Figure 1。離線時，PDF 以 PixelRAG {pixelrag} 渲染成每頁一張圖，並逐頁抽出文字。文字 chunk 以 bge-m3 {bgem3} 做 embedding，頁面圖片以多模態 embedding 模型處理，兩者分別存入每份文件自己的 FAISS 索引 {faiss}。線上時，不論輸入類型，每種方法只查自己的索引（Table 2）：文字 RAG 檢索 chunk 再對應到頁面；圖片 RAG 檢索頁面圖片（查詢圖片直接做 embedding）；混合 RAG 以 RRF {rrf} 融合兩份頁面排名，沒有文字層的頁面以其圖片排名補上文字排名。每種方法先檢索 10 個候選頁；問題中提到的頁面（「page 5」，依 PDF 頁碼或頁首頁尾的印刷頁碼）加入候選；再由生成模型以一次 listwise 呼叫 rerank，且只看該方法自己的證據（頁面文字、頁面圖片或兩者），前 3 頁交給生成模型。",
        "fig_arch": "系統架構：rag-api 內的工具，以及 LiteLLM proxy 後面的模型。所有模型呼叫都經過 LiteLLM，記錄 token 與延遲。",
        "fig_pipeline": "檢索流程。離線時，每個上傳檔案建成一個文字索引與一個圖片索引。線上時，不論輸入類型，文字 RAG 只查文字索引、圖片 RAG 只查圖片索引、混合 RAG 兩者都查；之後各自加入問題提到的頁面、rerank 並回答。",
        "input_caption": "各方法對每種輸入類型 embed 的內容與查詢的索引。",
        "input_head": ["", "文字", "圖片", "文字＋圖片"],
        "input_rows": [
            ["文字 RAG（文字索引）", "問題 → 文字 embedding", "由生成模型為圖片寫 caption → 文字 embedding；圖片本身不會進入文字索引", "問題 + caption → 文字 embedding"],
            ["圖片 RAG（圖片索引）", "問題 → 多模態 embedding，與頁面圖片比對", "圖片 → 多模態 embedding", "問題與圖片 → 一個多模態 embedding"],
            ["混合 RAG（兩個索引）", "以上兩者，以 RRF 融合", "文字端用 caption、圖片端用圖片，再融合", "以上兩者，以 RRF 融合"],
        ],
        "data": "題目取自 MMLongBench-Doc {mmlb}：可回答、證據只在單一頁、文件不超過 60 頁的題目。每份文件：4 題文字題（3 題證據為圖表、1 題純文字，若有）；同樣 3 題圖表題再附上證據頁最大的內嵌圖片（文字＋圖片題，與對應的文字題成對）；以及從其他頁面截取的 3 題純圖片題，標準答案為頁碼（Table 4）。",
        "data_caption": "文件、題目與 ingest。沒有文字層的頁面指可抽出的文字少於 50 字元的頁面（例如匯出成圖片的投影片）；ingest 包含渲染、抽字與建索引。",
        "design": "每份文件只 ingest 一次，成為獨立的 case；每一題是一個 turn，三種方法以相同的生成模型、prompt 模板與 k 同時執行。整套題目共跑 {r} 輪；準確度取第 1 輪（temperature 0），延遲與 token 取所有輪次的中位數。",
        "measures": "Hit@k：前 k 個檢索頁中含任一正確頁即為 1；MRR：第一個正確頁排名的倒數（未命中為 0）。答案依 MMLongBench-Doc 官方規則評分 {mmlb}：先由評分模型抽出短答案，整數需相等、浮點數容許 1%、字串用 ANLS ≥ 0.5 {stvqa}、列表逐項比對。純圖片題問的是「這張圖在哪一頁」，答案以整數規則與正確的 PDF 頁碼比對。",
        "models_caption": "模型與存取方式。三個 H100 模型以 vLLM {vllm} 提供服務。",
        "settings_caption": "實驗設定。",
        "repro": "全部以 Docker Compose 執行（rag-api、mcp、LiteLLM 1.113.5 與 PostgreSQL）。黃金集、評測與本報告分別由 <code>python -m eval.goldset</code>、<code>python -m eval.run_eval --rounds 3</code> 與 <code>python -m eval.report</code> 產生。資料集 PDF 以腳本下載，不重新散布。",
        "h_results": "3 Results（結果）", "h_acc": "3.1 檢索與答案", "h_eff": "3.2 成本：時間、模型呼叫與 token",
        "h_appb": "Appendix B. 補充圖表",
        "fig_overview": "各輸入類型與方法的檢索準確度（Hit@1、MRR）與回答準確度（第 1 輪）。",
        "desc_overview": "整體而言，{items}。每種方法的答案分數都低於 Hit@1：找到頁面是必要條件，但不是充分條件。",
        "fig_link": "正確頁有送到生成模型（在前 3 頁內）與沒有送到時的答案分數（第 1 輪）。",
        "desc_link": "正確頁有送到生成模型時，答案分數為 {inside}；沒有送到時為 {outside}。檢索決定了回答的上限，頁面送到之後則取決於生成模型。",
        "fig_offon": "左：每頁的離線成本（各方法需要的 ingest 部分，取各文件中位數）；右：每題的線上時間（各步驟中位數，只計方法有執行的題目；長條總和是各步驟中位數相加，略低於總時間的中位數）。",
        "desc_offon": "離線時，文字 RAG 每頁需要 {text_off} 秒（抽文字與文字索引），圖片 RAG {image_off} 秒（渲染與圖片索引），混合 RAG {mix_off} 秒（四項都需要）。線上每題需要 {online}，主要花在 rerank 與生成答案。",
        "desc_offon_online": "線上每題需要 {online}，主要花在 rerank 與生成答案。這次執行沒有記錄各 ingest 步驟的離線成本。",
        "fig_calls": "左：每題的模型呼叫次數（chat 與 embedding）；右：每題的輸入與輸出 token；皆為方法有執行之題目的中位數。",
        "desc_calls": "每題的 chat 呼叫：{chat}；embedding 呼叫：{emb}。成本主要來自輸入 token：{tokens}；答案的輸出 token 都在 {out_max} 以下。",
        "fig_costacc": "準確度對成本：每題輸入 token 中位數（橫線為中間一半題目的範圍），Hit@1（實心）與答案分數（空心），計算全部題目。",
        "desc_costacc": "{items}。",
        "desc_stage": "Rerank 對每種方法都是最大的提升（{rerank}）。",
        "desc_stage_fusion": "在 rerank 之前，改良融合方式讓混合 RAG 從 {plain} 提升到 {fused}。",
        "acc_caption": "各方法與輸入類型的準確度（第 1 輪）。",
        "limits_v4": "問題提到的頁面會排到候選最前面；rerank 回覆無法解析時會沿用這個順序，因此在這種情況下，是規則而不是 reranker 決定哪一頁排第一；頁碼感知這個階段本身也可能讓 rerank 前的 Hit@1 下降。rerank fallback 只計算完全讀不到 JSON 排序的回覆；排序為空或不是數字的回覆同樣沿用原順序，但沒有計入。",
        "eff_caption": "各方法的效率：所有輪次的中位數，只計算方法實際有執行的題目（n）；文字 RAG 在沒有文字層的文件上不會執行。",
        "calls_caption": "模型呼叫的組成（每題；經 LiteLLM 的 chat 與 embedding 呼叫）。",
        "calls_head": ["方法", "文字題", "附查詢圖片", "呼叫內容"],
        "calls_rows": [["Text RAG", "3", "4", "caption（有圖時）· 文字 embedding · rerank · 回答"],
                       ["Image RAG", "3", "3", "多模態 embedding · rerank · 回答"],
                       ["Mixed RAG", "4", "5", "caption（有圖時）· 文字 embedding · 多模態 embedding · rerank · 回答（文件沒有文字層時少一次）"]],
        "fig_time": "各輸入類型的每題時間（所有輪次，只計有執行的題目）：每個點是一題，星號為中位數。",
        "fig_tin": "各輸入類型的每題輸入 token（所有輪次，只計有執行的題目）。",
        "h_disc": "4 Discussion（討論）",
        "disc_types": "依輸入類型，Hit@1 最佳者為{items}。",
        "disc_rrf": "混合 RAG 沒有結合兩份排名的優點。在 {doc} 中，{total} 頁裡有 {n} 頁沒有文字層。這些頁面不會出現在文字排名中，因此在 RRF 下，只被圖片排名找到的頁面只得到一項分數 1/(k+r)，而兩份排名都有的頁面得到兩項，排名就超過它。在文字＋圖片題上，混合 RAG 的 Hit@1 為 {mix}，圖片 RAG 為 {image}。下一步可嘗試以分數融合，或讓某份排名缺少的頁面以中性排名參與計算。",
        "disc_cost": "文字 RAG 每題用的輸入 token 最少（{t_tok}）；圖片與混合 RAG 會把頁面圖片送給 reranker 與生成模型（{i_tok} 與 {m_tok}）。每題時間差不多（{times}），因為三種方法的時間主要都花在 rerank 與生成答案。",
        "h_limits": "5 Limitations（限制）",
        "limits": "每種輸入類型 {per_type} 題、來自 {d} 份文件，小的差異不具統計顯著性。圖片題為自動產生，並由建置系統的同一人抽查。延遲為經由遠端 API 的端到端時間，受網路與服務負載影響。每種模態只測試了一個生成模型與一個 embedding 模型。Reranker 就是生成模型本身，不是獨立的 reranker，而且 listwise rerank 對 prompt 與候選順序敏感。印刷頁碼是以啟發式規則從頁首頁尾文字讀出。文字＋圖片題就是附上圖片的文字題，因此兩種輸入類型並非獨立。",
        "h_stage": "3.3 提升從哪裡來",
        "fig_pair_out": "圖片有幫助嗎？附上證據圖後，答案分數變好、不變或變差的題目對數（第 1 輪）。",
        "stage_caption": "各檢索階段的 Hit@1（第 1 輪）；plain RRF 為混合 RAG 改良融合前的結果。",
        "fig_stage": "各檢索階段後的 Hit@1（第 1 輪）。",
        "fig_curve": "rerank 後 k = 1–5 的 Hit@k。",
        "fig_doc": "各文件 × 方法的 Hit@1。",
        "fig_buckets": "rerank 後正確頁的排名分布（題數）。",
        "disc_rerank": "Rerank 讓 Hit@1 改變（頁碼感知後 → rerank 後）：{items}。每題成本中位數為 {costs}；{total} 次 rerank 中有 {fallbacks} 次回覆無法解析，沿用檢索順序。",
        "disc_pageref": "{q} 題提到頁碼。頁碼感知讓 Hit@1 改變（檢索後 → 頁碼感知後，全部題目）：{items}。",
        "disc_pageref_n": "{q} 題提到頁碼。頁碼感知讓 Hit@1 改變（檢索後 → 頁碼感知後，全部題目）：{items}。",
        "disc_pageref_sub": "只看這些題目：提到的頁面在 {q} 題中有 {gold_in} 題包含正確頁；Hit@1 變化（檢索後 → 頁碼感知後 → rerank 後）：{items}。這條規則只負責加入候選，正確頁能否排到第一，取決於 reranker 能否分辨這些候選。",
        "disc_textless": "{d} 份文件中有 {k} 份（{docs}）沒有文字層，因此文字 RAG 在這些文件的 {q} 題都找不到任何頁面。在其他文件上，rerank 後的 Hit@1 為：{items}。",
        "disc_fusion": "融合方式：混合 RAG 檢索後的 Hit@1，plain RRF 為 {plain}，讓沒有文字層的頁面保留圖片排名後為 {fused}。",
        "disc_pairs": "同一個問題附上證據圖後，Hit@1 改變 {hits}，答案分數改變 {scores}（文字 → 文字＋圖片）。",
        "disc_examples": "實例（每種輸入類型一題，完整列表見附錄）：{items}。",
        "disc_pages": "第 {id} 題提到「Page {n}」，但證據在 {pages}：印刷頁碼與 PDF 頁序不同（例如跨頁排版）。向量不含頁碼，只有頁碼感知規則能用上它：它會把該 PDF 頁與印有該頁碼的頁面都加入候選。rerank 後正確頁排名：{ranks}。",
        "pdf_page": "PDF 第 {p} 頁", "rank": "第 {r} 名", "no_rank": "不在前 5 名", "sep": "、",
        "h_concl": "6 Conclusion（結論）",
        "concl": "本個人實驗執行於 {date}。{conclusion}{rrf}",
        "types": {"text": "文字題", "image": "圖片題", "text+image": "文字＋圖片題"},
        "best_item": "「{x}」{w}（{score}）", "item_sep": "；", "space": "", "tie_sep": "，",
        "costacc_item": "{m}：每題 {x} token，整體 Hit@1 {h}（{n} 題）、答案分數 {a}",
        "method": "方法", "input": "輸入類型", "tokens_in": "輸入 token", "tokens_out": "輸出 token",
        "calls": "模型呼叫", "settings_rows": [
            ("每種方法檢索的頁數（用於 Hit@k / MRR）", "5"), ("送給生成模型的頁數（k）", "3"),
            ("文字 chunk 大小 / 重疊", "800 / 100 字元"), ("PDF 渲染解析度", "200 DPI，每頁一張 JPEG"),
            ("生成 temperature", "0（關閉 thinking）"), ("RRF 常數 k", "60"),
            ("混合 RAG 每份排名的候選數", "20 頁"), ("輪數", "3（準確度取第 1 輪，延遲取所有輪次中位數）"),
            ("Rerank", "每種方法 10 個候選，以生成模型做一次 listwise 呼叫；頁面圖片 768 px"),
            ("沒有文字層（融合用）", "頁面文字少於 50 字元"),
            ("每份 PDF 頁數上限", "60"), ("向量索引", "FAISS IndexFlatIP，L2 正規化後的 cosine"),
            ("執行評測的機器", "WSL2，16 CPU 核心，7.6 GB RAM，無 GPU"),
        ],
        "roles": {"answers, rerank and image captions (all three methods)": "回答、rerank 與圖片 caption（三種方法共用）",
                  "judge (answer extraction)": "評分（抽出答案）", "text embedding": "文字 embedding",
                  "image and text+image embedding": "圖片與文字＋圖片 embedding"},
        "h_cite": "How to cite（引用方式）", "h_refs": "References（參考文獻）",
        "h_app": "Appendix A. 逐題結果",
        "app_note": "第 1 輪。粗體 = 正確頁。Rank = 第一個正確頁在前 5 名中的位置。",
        "image_only": "（純圖片）", "doc": "文件", "pages": "頁數", "format": "格式", "size": "大小",
        "textless": "沒有文字層的頁數", "runs": "n", "questions": "題數（文字 / 圖片 / 文字＋圖片）",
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
            # a method that errored (e.g. no text layer) answered nothing: 0, as Hit@1 already counts it
            scores = [r["score"] or 0.0 for r in rows if r.get("score") is not None or r.get("error")]
            acc[(m, t)] = {"hit": [mean(hit_at_k(r["ranked_page_nos"], g(r), k) for r in rows) for k in (1, 3, 5)],
                           "mrr": mean(mrr(r["ranked_page_nos"], g(r)) for r in rows),
                           "score": mean(scores) if scores else None, "n": len(rows)}
    return acc


def _arrows(pairs: dict[str, tuple[float, float]], sep: str) -> str:
    return sep.join(f"{METHOD_NAMES[m]} {a:.2f} → {b:.2f}" for m, (a, b) in pairs.items())


def _v4_section(d: "_Doc", t: dict, results: list[dict], gold: dict) -> tuple[str, str]:
    """Section 3.3 figures and the Discussion paragraphs computed from stage rankings; empty before v4 data."""
    stages = findings.stage_hit1(results, gold)
    if not stages:
        return "", ""
    first = [r for r in results if r["round"] == 1 and r.get("stage_rankings")]
    stage_names = [s for s in findings.STAGES if any(s in v for v in stages.values())]
    steps = findings.step_medians(results, gold)
    pairs = findings.paired(results, gold)
    stage_table = d.table(t["stage_caption"], [t["method"], *(s.replace("_", " ") for s in stage_names)],
                          [[METHOD_NAMES[m], *(_f(v.get(s)) if s in v else "—" for s in stage_names)] for m, v in stages.items()])
    rerank = findings.rerank_effect(results, gold)
    desc = t["desc_stage"].format(rerank=_arrows(rerank, t["sep"]))
    if "retrieve_plain" in stages.get("mix", {}):
        desc += t["desc_stage_fusion"].format(plain=f"{stages['mix']['retrieve_plain']:.2f}",
                                              fused=f"{stages['mix']['retrieve']:.2f}")
    figs = [stage_table, d.figure(t["fig_stage"], figures.line_chart(
        [s.replace("_", " ") for s in stage_names], {m: [v.get(s) for s in stage_names] for m, v in stages.items()},
        x_label="stage", y_label="Hit@1")), f'<p class="desc">{desc}</p>']

    paragraphs = []
    coverage = findings.text_coverage(results, gold)
    if coverage:
        docs_in_run = len({gold[r["id"]]["doc_id"] for r in first})
        paragraphs.append(t["disc_textless"].format(
            k=len(coverage["docs"]), d=docs_in_run, docs=html.escape(", ".join(coverage["docs"])), q=coverage["questions"],
            items=t["sep"].join(f"{METHOD_NAMES[m]} {v:.2f}" for m, v in coverage["hit1_on_text_docs"].items())))
    page_ref, questions = findings.page_ref_effect(results, gold)
    if page_ref:
        key = "disc_pageref" if questions == 1 else "disc_pageref_n"
        sub = findings.page_ref_questions(results, gold)
        steps_text = t["sep"].join(f"{METHOD_NAMES[m]} " + " → ".join(f"{v[s]:.2f}" for s in ("retrieve", "page_ref", "rerank"))
                                   + f" (n={sub['n'][m]})" for m, v in sub["by_stage"].items())
        paragraphs.append(t[key].format(q=questions, items=_arrows(page_ref, t["sep"])) + t["space"] +
                          t["disc_pageref_sub"].format(gold_in=sub["gold_in_refs"], q=sub["questions"], items=steps_text))
    rerank = findings.rerank_effect(results, gold)
    if rerank:
        costs = t["sep"].join(f"{METHOD_NAMES[m]} {_s(v['rerank'])}" for m, v in steps.items() if "rerank" in v)
        paragraphs.append(t["disc_rerank"].format(items=_arrows(rerank, t["sep"]), costs=costs, total=len(first),
                                                  fallbacks=sum(bool(r.get("rerank_fallback")) for r in first)))
    if "retrieve_plain" in stages.get("mix", {}):
        paragraphs.append(t["disc_fusion"].format(plain=f"{stages['mix']['retrieve_plain']:.2f}",
                                                  fused=f"{stages['mix']['retrieve']:.2f}"))
    if pairs:
        paragraphs.append(t["disc_pairs"].format(hits=_arrows({m: p["hit1"] for m, p in pairs.items()}, t["sep"]),
                                                 scores=_arrows({m: p["score"] for m, p in pairs.items()}, t["sep"])))
    return "".join(figs), "".join(f"<p>{p}</p>" for p in paragraphs)


def build_report(results: list[dict], gold: dict[str, dict], ingest_ms: dict[str, int],
                 textless: dict[str, tuple[int, int]] | None = None, lang: str = "en", run_date: str = "",
                 models: list[ModelSpec] | None = None, doc_info: dict[str, dict] | None = None) -> str:
    t, d = T[lang], _Doc()
    models = models if models is not None else model_specs()
    results = [r for r in results if r["id"] in gold]  # stale rows from an older goldset
    # ingest.json holds {doc: ms} (older runs) or {doc: {"ms", "pages", "steps"}} (eval.measure_ingest)
    ingest_full = ingest_ms
    ingest_ms = {doc: v["ms"] if isinstance(v, dict) else v for doc, v in ingest_full.items()}
    textless = textless or {}
    first = [r for r in results if r["round"] == 1]
    rounds = len({r["round"] for r in results})
    acc = _accuracy(first, gold)
    types = [x for x in INPUT_TYPES if any((m, x) in acc for m in METHODS)]

    def best(x: str) -> str:
        top = max(acc[(m, x)]["hit"][0] for m in METHODS if (m, x) in acc)
        winners = [METHOD_NAMES[m] for m in METHODS if (m, x) in acc and acc[(m, x)]["hit"][0] == top]
        return t["best_item"].format(x=t["types"][x], w=" / ".join(winners),
                                     score=f"{top:.2f}{t['tie_sep'] + t['tie'] if len(winners) > 1 else ''}")

    # cost statistics count only questions a method ran: one that stopped at once spent nothing (findings._runs)
    per_method = {m: [r for r in results if r["method"] == m and not r.get("error")] for m in METHODS}
    med = lambda m, key: median(r[key] for r in per_method[m]) if per_method[m] else 0  # noqa: E731
    best_items = t["item_sep"].join(best(x) for x in types)
    times = t["sep"].join(f"{METHOD_NAMES[m]} {_s(med(m, 'total_ms'))}" for m in METHODS if per_method[m])
    docs = list(dict.fromkeys(g["doc_id"] for g in gold.values()))

    # --- tables and figures ----------------------------------------------------------------------
    rq = d.table(t["rq_caption"], ["", t["question"]], [[a, b] for a, b in t["rq"]])
    input_table = d.table(t["input_caption"], t["input_head"], t["input_rows"])
    # tables and figures are numbered in creation order, so build them in document order
    models_table = d.table(d.fill(t["models_caption"]), [t["model"], t["role"], t["access"]],
                           [[html.escape(s.display), t["roles"].get(s.role, s.role), s.access] for s in models])
    doc_info = doc_info or {}
    data_rows = []
    for doc in docs:
        counts = [sum(1 for g in gold.values() if g["doc_id"] == doc and g["input_type"] == x) for x in INPUT_TYPES]
        n_less, total = textless.get(doc, (None, None))
        info = doc_info.get(doc, {})
        data_rows.append([html.escape(doc), info.get("kind", "—").upper(),
                          f"{info['size_bytes'] / 2**20:.1f}&nbsp;MB" if info.get("size_bytes") else "—", str(total or "—"),
                          "—" if n_less is None else f"{n_less} / {total} ({n_less / total:.0%})",
                          " / ".join(map(str, counts)), _s(ingest_ms[doc]) if doc in ingest_ms else "—"])
    data_table = d.table(t["data_caption"], [t["doc"], t["format"], t["size"], t["pages"], t["textless"],
                                             t["questions"], t["ingest"]], data_rows)
    settings_table = d.table(t["settings_caption"], [t["setting"], t["value"]], [list(r) for r in t["settings_rows"]])
    acc_table = d.table(t["acc_caption"], [t["method"], t["input"], "Hit@1", "Hit@3", "Hit@5", "MRR", t["answer_score"],
                                           "n"],
                        [[METHOD_NAMES[m], t["types"][x], *(_f(h) for h in a["hit"]), _f(a["mrr"]), _f(a["score"]),
                          str(a["n"])]
                         for (m, x), a in acc.items()])
    steps = [s for s in STEP_ORDER if any(s in r["step_ms"] for r in results)]
    step_med = {m: {s: (median(r["step_ms"][s] for r in per_method[m] if s in r["step_ms"])
                        if any(s in r["step_ms"] for r in per_method[m]) else None) for s in steps} for m in METHODS}
    eff_table = d.table(t["eff_caption"], [t["method"], *steps, t["total"], t["tokens_in"], t["tokens_out"],
                                           t["calls"], t["runs"]],
                        [[METHOD_NAMES[m], *(_s(step_med[m][s]) if step_med[m][s] is not None else "—" for s in steps),
                          _s(med(m, "total_ms")), f"{med(m, 'tokens_in'):.0f}", f"{med(m, 'tokens_out'):.0f}",
                          f"{med(m, 'llm_calls'):.0f}", str(len(per_method[m]))] for m in METHODS if per_method[m]])
    calls_table = d.table(t["calls_caption"], t["calls_head"], t["calls_rows"])

    # --- figures, built in document order (figures are numbered as they are created) -------------------------------
    ran = [m for m in METHODS if per_method[m]]
    names = lambda vals, fmt="{:.2f}": t["sep"].join(f"{METHOD_NAMES[m]} {fmt.format(v)}"  # noqa: E731
                                                     for m, v in vals.items())
    desc = lambda text: f'<p class="desc">{text}</p>'  # noqa: E731
    fig_pipeline = d.figure(t["fig_pipeline"], figures.pipeline_svg(models))
    fig_arch = d.figure(t["fig_arch"], figures.system_svg(models))

    # 3.1 retrieval and answers
    scores = findings.score_distributions(results, gold)
    answer_all = {m: mean(s for x in scores for s in scores[x].get(m, [])) for m in METHODS
                  if any(scores[x].get(m) for x in scores)}
    hit_all = {m: mean(hit_at_k(r["ranked_page_nos"], gold[r["id"]]["gold_pages"], 1) for r in first if r["method"] == m)
               for m in METHODS if any(r["method"] == m for r in first)}
    fig_overview = d.figure(t["fig_overview"], figures.bar_panels(
        {x: {m: [acc[(m, x)]["hit"][0], acc[(m, x)]["mrr"], acc[(m, x)]["score"]] for m in METHODS if (m, x) in acc}
         for x in types}, groups=["Hit@1", "MRR", "answer"], y_label="accuracy"))
    fig_overview += desc(t["desc_overview"].format(items=t["sep"].join(
        f"{METHOD_NAMES[m]} Hit@1 {hit_all[m]:.2f} / {t['answer_score'].lower()} {answer_all.get(m, 0):.2f}"
        for m in hit_all)))
    link = findings.answer_by_retrieval(results, gold)
    link_text = lambda side: t["sep"].join(  # noqa: E731
        f"{METHOD_NAMES[m]} {'—' if v[side][0] is None else f'{v[side][0]:.2f}'} (n={v[side][1]})" for m, v in link.items())
    fig_link = (d.figure(t["fig_link"], figures.bar_chart(
        ["gold page reached the generator", "gold page did not"],
        {m: [v["in"][0], v["out"][0]] for m, v in link.items()}, y_label="answer score", y_max=1.0)) +
        desc(t["desc_link"].format(inside=link_text("in"), outside=link_text("out")))) if link else ""

    # 3.2 cost: time (offline and online), model calls and tokens
    offline = findings.offline_per_page(ingest_full)
    steps_med = findings.step_medians(results, gold)
    online_svg = figures.stacked_bars(
        [METHOD_NAMES[m] for m in ran], {s: [steps_med.get(m, {}).get(s, 0) / 1000 for m in ran]
                                         for s in figures.STEP_COLORS if any(s in v for v in steps_med.values())},
        figures.STEP_COLORS, y_label="online s per question", fmt="{:.1f}", width=360)
    online = names({m: med(m, "total_ms") / 1000 for m in ran}, "{:.1f} s")
    if offline:
        offline_svg = figures.stacked_bars(
            [METHOD_NAMES[m] for m in offline], {p: [offline[m].get(p, 0) for m in offline]
                                                 for p in figures.OFFLINE_COLORS},
            figures.OFFLINE_COLORS, y_label="offline s per page", fmt="{:.2f}", width=360)
        total_off = {m: f"{sum(v.values()):.2f}" for m, v in offline.items()}
        fig_offon = d.figure(t["fig_offon"], offline_svg + online_svg) + desc(t["desc_offon"].format(
            text_off=total_off["text"], image_off=total_off["image"], mix_off=total_off["mix"], online=online))
    else:
        fig_offon = d.figure(t["fig_offon"], online_svg) + desc(t["desc_offon_online"].format(online=online))
    calls = findings.call_split(results, gold)
    tokens = {m: (med(m, "tokens_in"), med(m, "tokens_out")) for m in ran}
    fig_calls = d.figure(t["fig_calls"], figures.stacked_bars(
        [METHOD_NAMES[m] for m in calls], {"chat": [c for c, _ in calls.values()],
                                           "embedding": [e for _, e in calls.values()]},
        figures.PAIR_COLORS, y_label="calls per question", width=360) + figures.stacked_bars(
        [METHOD_NAMES[m] for m in ran], {"input": [tokens[m][0] for m in ran], "output": [tokens[m][1] for m in ran]},
        figures.TOKEN_COLORS, y_label="tokens per question", width=360)) + desc(t["desc_calls"].format(
            chat=names({m: c for m, (c, _) in calls.items()}, "{:.0f}"),
            emb=names({m: e for m, (_, e) in calls.items()}, "{:.0f}"),
            tokens=names({m: v[0] for m, v in tokens.items()}, "{:,.0f}"),
            out_max=f"{50 * -(-max(v[1] for v in tokens.values()) // 50):.0f}"))

    # 3.3 where the gains come from, and accuracy against cost
    stage_section, stage_paragraphs = _v4_section(d, t, results, gold)
    tok_runs = findings.distributions(results, gold, "tokens_in")
    costacc_points = {}
    for m in ran:
        vals = sorted(v for x in tok_runs for v in tok_runs[x].get(m, []))
        q1, q3 = (quantiles(vals, n=4)[::2] if len(vals) > 1 else (vals[0], vals[0]))
        costacc_points[m] = (median(vals), q1, q3, hit_all.get(m, 0.0), answer_all.get(m, 0.0))
    fig_costacc = d.figure(t["fig_costacc"], figures.cost_accuracy(costacc_points, x_label="input tokens")) + desc(
        t["desc_costacc"].format(items=t["item_sep"].join(
            t["costacc_item"].format(m=METHOD_NAMES[m], x=f"{x:,.0f}", h=f"{h:.2f}", a=f"{a:.2f}",
                                     n=sum(r["method"] == m for r in first))
            for m, (x, _, _, h, a) in costacc_points.items())))

    # Appendix B: supplementary figures
    def dots(key: str, panels: dict, **kw) -> str:  # no figure (and no figure number) without data
        return d.figure(t[key], figures.dot_strip(panels, **kw)) if panels else ""

    appendix_b = [dots("fig_time", findings.distributions(results, gold, "total_ms"), y_label="seconds", scale=1000),
                  dots("fig_tin", tok_runs, y_label="input tokens"),
                  d.figure(t["fig_curve"], figures.line_chart([1, 2, 3, 4, 5], findings.hit_curve(results, gold),
                                                              x_label="k", y_label="Hit@k"))]
    per_doc = findings.per_doc_hit1(results, gold)
    appendix_b.append(d.figure(t["fig_doc"], figures.heatmap(
        list(per_doc), [METHOD_NAMES[m] for m in METHODS], [[per_doc[doc].get(m) for m in METHODS] for doc in per_doc])))
    buckets = findings.rank_buckets(results, gold)
    appendix_b.append(d.figure(t["fig_buckets"], figures.stacked_bars(
        [METHOD_NAMES[m] for m in buckets],
        {name: [buckets[m][i] for m in buckets] for i, name in enumerate(figures.BUCKET_COLORS)},
        figures.BUCKET_COLORS, y_label="Questions")))
    outcomes = findings.paired_outcomes(results, gold)
    if outcomes:
        appendix_b.append(d.figure(t["fig_pair_out"], figures.stacked_bars(
            [METHOD_NAMES[m] for m in outcomes],
            {k: [outcomes[m][i] for m in outcomes] for i, k in enumerate(figures.OUTCOME_COLORS)},
            figures.OUTCOME_COLORS, y_label="question pairs")))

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
        app_rows.append([gid, t["types"][g["input_type"]], html.escape(g.get("question") or t["image_only"]),
                         " ".join(f"p.{p}" for p in g["gold_pages"]), *cells])
    app_table = d.table(t["app_note"], ["id", t["input"], t["question"], t["gold"], *METHODS], app_rows)

    # --- conclusions and the RRF finding, chosen from the data -------------------------------------
    overall = {m: mean(hit_at_k(r["ranked_page_nos"], gold[r["id"]]["gold_pages"], 1)
                       for r in first if r["method"] == m) for m in METHODS if any(r["method"] == m for r in first)}
    top = max(overall.values()) if overall else 0.0
    cheap = min((m for m in METHODS if per_method[m]), key=lambda m: med(m, "tokens_in"), default="text")
    conclusion = t["conclusion"].format(
        best=t["and"].join(METHOD_NAMES[m] for m in METHODS if overall.get(m) == top), score=f"{top:.2f}",
        cheap=METHOD_NAMES[cheap], tokens=f"{med(cheap, 'tokens_in'):.0f}")
    # with stage rankings (v4) the fusion fix is measured directly; the old text-less RRF explanation is for v3 data
    rrf = None if findings.stage_hit1(results, gold) else findings.rrf_finding(results, gold, textless)
    counts = sorted({sum(g["input_type"] == x for g in gold.values()) for x in types})
    per_type = "–".join(map(str, dict.fromkeys([counts[0], counts[-1]]))) if counts else "0"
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
    cost_text = t["disc_cost"].format(t_tok=f"{med('text', 'tokens_in'):,.0f}", times=times,
                                      i_tok=f"{med('image', 'tokens_in'):,.0f}", m_tok=f"{med('mix', 'tokens_in'):,.0f}")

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
<h3>{t['h_sys']}</h3><p>{d.fill(t['sys'])}</p>{fig_pipeline}{input_table}
<h3>{t['h_impl']}</h3><p>{d.fill(t['impl'])}</p>{fig_arch}{models_table}
<h3>{t['h_data']}</h3><p>{d.fill(t['data'])}</p>{data_table}
<h3>{t['h_design']}</h3><p>{t['design'].format(r=rounds)}</p>
<h3>{t['h_measures']}</h3><p>{d.fill(t['measures'])}</p>
<h3>{t['h_settings']}</h3>{settings_table}
<h3>{t['h_repro']}</h3><p>{t['repro']}</p>
<h2>{t['h_results']}</h2>
<h3>{t['h_acc']}</h3>{fig_overview}{fig_link}{acc_table}
<h3>{t['h_eff']}</h3>{fig_offon}{fig_calls}{eff_table}{calls_table}
<h3>{t['h_stage']}</h3>{stage_section}{fig_costacc}
<h2>{t['h_disc']}</h2><p>{t['disc_types'].format(items=best_items)}</p><p>{rrf_text}</p>{stage_paragraphs}<p>{cost_text}</p><p>{examples_text}</p>{pages_text}
<h2>{t['h_limits']}</h2><p>{t['limits'].format(per_type=per_type, d=len(docs))}{t['space'] + t['limits_v4'] if stage_section else ''}</p>
<h2>{t['h_concl']}</h2><p>{t['concl'].format(date=html.escape(run_date), conclusion=conclusion, rrf=rrf_clause)}</p>
<h2>{t['h_cite']}</h2><pre>{html.escape(BIBTEX)}</pre>
<h2>{t['h_refs']}</h2><ol class="refs">{refs}</ol>
<h2>{t['h_app']}</h2>{app_table}
<h2>{t['h_appb']}</h2>{''.join(appendix_b)}
</body></html>"""


def _cases(results: list[dict], gold: dict) -> dict[str, int]:
    case_of: dict[str, int] = {}
    for r in results:
        if r["id"] in gold:
            case_of.setdefault(gold[r["id"]]["doc_id"], r["case_id"])
    return case_of


def textless_pages(db_path: Path, results: list[dict], gold: dict) -> dict[str, tuple[int, int]]:
    """Per document: (pages without a text layer, total pages). Same rule as mixed RAG's fusion: fewer than
    TEXTLESS_CHARS characters of extracted text."""
    if not db_path.exists():
        return {}
    db, out = sqlite3.connect(db_path), {}
    for doc, case_id in _cases(results, gold).items():
        texts = [row[0] or "" for row in db.execute("SELECT text FROM pages WHERE case_id=?", (case_id,))]
        if texts:
            out[doc] = (sum(len(t.strip()) < TEXTLESS_CHARS for t in texts), len(texts))
    return out


def doc_info(db_path: Path, results: list[dict], gold: dict) -> dict[str, dict]:
    """Per document: file format and size, from the evaluation cases in the platform DB."""
    if not db_path.exists():
        return {}
    db, out = sqlite3.connect(db_path), {}
    for doc, case_id in _cases(results, gold).items():
        row = db.execute("SELECT kind, size_bytes FROM files WHERE case_id=? AND name=?", (case_id, doc)).fetchone()
        if row:
            out[doc] = {"kind": row[0], "size_bytes": row[1]}
    return out


def main() -> None:
    gold = {r["id"]: r for r in map(json.loads, (OUT / "goldset.jsonl").read_text().splitlines())}
    results_path = OUT / "results.jsonl"
    results = [json.loads(line) for line in results_path.read_text().splitlines()]
    ingest_ms = json.loads((OUT / "ingest.json").read_text())
    run_date = datetime.fromtimestamp(results_path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d")
    textless, info = textless_pages(DB, results, gold), doc_info(DB, results, gold)
    for lang, name in (("en", "report.html"), ("zh-TW", "report.zh-TW.html")):
        html_text = build_report(results, gold, ingest_ms, textless, lang, run_date, doc_info=info)
        for out_dir in (OUT, PUBLISH):  # the app reads data/eval; the README and GitHub Pages link docs/
            (out_dir / name).write_text(html_text)
            print(f"wrote {out_dir / name}")


if __name__ == "__main__":
    main()
