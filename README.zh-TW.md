# multi-rag-lab

[English](README.md)（英文版為主要版本，本檔為繁體中文版）

一個自建的網頁 agent 平台：上傳 PDF / HTML / URL，輸入文字、圖片或兩者的問題，**同時用文字 RAG、圖片 RAG、混合 RAG 三種方法回答**，即時串流每一步的工具與耗時，並用公開資料集的小型評測量化三者的差異。

> 版本：v0.1（2026-12-21）。程式已實作，見[快速開始](#快速開始)；實作計畫在 [docs/superpowers/plans/](docs/superpowers/plans/2026-12-21-multi-rag-lab.md)。
> 技術決策見 §8。

## 目錄

- [目標](#目標)
- [1. 名詞](#1-名詞)
- [2. 架構](#2-架構)
- [3. 固定流程](#3-固定流程pipelines)
- [4. 資料模型](#4-資料模型sqlite提案)
- [5. 前端顯示設計](#5-前端顯示設計)
- [6. 實驗設計](#6-實驗設計)
- [7. 資料來源](#7-資料來源)
- [8. 技術決策](#8-技術決策)
- [9. 驗收標準](#9-驗收標準)
- [10. 風險](#10-風險)
- [快速開始](#快速開始)
- [Demo 錄影腳本](#demo-錄影腳本)
- [設定](#設定)
- [資料出處與授權](#資料出處與授權)
- [附錄：原始需求](#附錄原始需求2026-12-19)

---

## 目標

### 為什麼做

- **作品集**：螢幕錄影實際操作，展示「agent 平台 × 多種 RAG」的整合能力與比較結果。
- **個人研究**：用少量但可信的資料，回答「在『上傳文件後問問題』的情境下，三種 RAG 各自擅長什麼、代價是什麼」。

### 研究問題

1. 對**文字問題**、**圖片問題（以圖搜圖）**、**文字＋圖片問題**，三種 RAG 的檢索準確度（Hit@k、MRR）與答案正確率各是多少？
2. 三種 RAG 的效率代價（解析／建索引時間、檢索時間、生成時間、token 用量）差多少？

### 要做

- 自建網頁前端：左側 case 歷史清單（≥3）、主畫面三欄並排三種 RAG、串流顯示步驟與耗時、檔案管理。
- 每個 case 的檔案與索引互相隔離；同一個 case 內可追問，每題獨立檢索。
- 答案除文字外，附命中頁面的截圖（可以直接以圖回答）。
- RAG 服務與前端解耦：同一服務提供 HTTP（給前端／評測）與 MCP（給任何 agent）。
- LiteLLM 作為所有模型呼叫的閘道，用它的 UI 呈現 token、延遲、呼叫統計。
- 一鍵評測腳本：MMLongBench-Doc 子集 + 自動產生的圖片題，輸出 `report.html`。
- 每個 case 可匯出成單一 HTML 檔，離線重播，作為作品集 demo。
- 加分項：同一個 MCP 接到 Hermes Desktop 示範一次。

### 不做（這版）

- 自由 agent（agent 自行決定查幾次、改寫查詢）——評測與 demo 都用固定流程。
- 從頁面裁切出單張圖（回傳單位是整頁截圖）。
- 大規模資料集、模型微調、多使用者／登入、正式部署。
- HTML / URL 的評測（只用於 demo）。

### 做到了也算失敗

- 三種方法用了不同的生成模型、不同的 k 或不同的資料，導致比較不公平。
- 評測數據和 demo 走不同的程式路徑（評測數字無法代表 demo 系統）。
- 把 API key、私人端點資訊或資料集 PDF（CC BY-NC）commit 進 repo。

### 成功長什麼樣

- 一段約 3 分鐘的錄影：3 個 case 分別示範三種輸入，三欄即時串流出結果與證據截圖。
- 一份 `report.html`：依方法 × 輸入類型列出準確度與效率，並有逐題明細。
- LiteLLM UI 上能依 method / stage 篩出呼叫與 token 統計。
- 可離線打開的 case demo HTML。

---

## 1. 名詞

| 名詞 | 意義 |
|---|---|
| **Case** | 一組上傳的檔案 + 圍繞它的多輪問答。隔離單位：每個 case 的檔案、頁面、索引互不可見。 |
| **Method** | `text`（文字 RAG）、`image`（圖片 RAG）、`mix`（混合 RAG）。 |
| **Turn** | case 內的一次提問（文字、圖片或兩者）。每個 turn 三種 method 各跑一次。 |
| **Step** | 固定流程中的一步（render、extract、embed、caption、retrieve、generate…），各自記錄耗時與 token。 |
| **Page** | 檢索與評測的基本單位：PDF 的一頁；HTML/URL 則是一個縱向長條 tile。 |

---

## 2. 架構

### 2.1 架構圖

```mermaid
flowchart LR
  subgraph Client
    UI[Web UI<br/>左: case 清單 / 中: 三欄]
    EVAL[eval.py<br/>評測腳本]
    HERMES[Hermes Desktop<br/>加分項]
  end

  subgraph rag-api["rag-api（容器）"]
    HTTP[HTTP + SSE API]
    MCP[MCP server]
    CORE[RAG core<br/>ingest / 3 pipelines]
    DB[(SQLite<br/>cases/turns/results)]
    FS[(data/cases/&lt;id&gt;/<br/>檔案・頁面PNG・索引)]
  end

  LLM[LiteLLM proxy + Postgres<br/>UI: token / latency / calls]
  API[LLM API（OpenAI 相容）<br/>bge-m3・Qwen4 生成・gpt-oss judge]
  IMGEMB[OpenRouter<br/>voyage-multimodal-3.5]

  UI -- HTTP/SSE --> HTTP
  EVAL -- HTTP/SSE --> HTTP
  HERMES -- MCP --> MCP
  HTTP --> CORE
  MCP --> CORE
  CORE --> DB
  CORE --> FS
  CORE -- 所有模型呼叫<br/>帶 method/stage/case 標籤 --> LLM
  LLM --> API
  LLM --> IMGEMB
```

### 2.2 元件與職責

| 元件 | 職責 | 不做 |
|---|---|---|
| **Web UI** | case 管理、上傳、提問、三欄串流顯示、歷史回看、匯出 | 不直接呼叫模型 |
| **rag-api** | 唯一的業務邏輯：ingest、三條 pipeline、儲存、SSE 串流；同時提供 HTTP 與 MCP 兩種入口 | 不含 agent 迴圈（固定流程） |
| **LiteLLM** | 統一模型閘道；記錄每次呼叫的 token、延遲、metadata；提供 Admin UI | — |
| **圖片 embedding** | OpenRouter `voyage-multimodal-3.5`：把頁面截圖／查詢圖片轉向量 | — |
| **eval.py** | 讀黃金集 → 透過 HTTP 建 case、上傳、提問 → 計分 → `report.html` | 不走任何 UI 以外的捷徑 |
| **Hermes Desktop**（加分） | 透過 MCP 呼叫同一個 rag-api | — |

**解耦原則**：rag-api 對前端只暴露 HTTP/SSE、對 agent 只暴露 MCP；換前端或換 agent 不改 rag-api。

### 2.3 部署（docker compose）

```
services:
  rag-api      # FastAPI：HTTP+SSE、靜態前端檔案（:8000）
  mcp          # 同一份程式與資料的 MCP server，streamable HTTP（:8001/mcp）
  litellm      # LiteLLM proxy，config 內定義模型別名 gen / judge / text-embed / img-embed（:4000）
  postgres     # LiteLLM 的 spend log 與 UI 資料
```
- 前端為靜態檔案，由 rag-api 直接提供，不另起服務。
- `data/` 以 volume 掛載，重啟不遺失。
- 金鑰與端點只放 `.env`（git 忽略），見[設定](#設定)。

---

## 3. 固定流程（Pipelines）

### 3.1 Ingest（上傳時執行一次，三種 method 共用產物）

```
PDF ──┬─ PixelRAG render_pdf（poppler, 200 DPI）── 每頁 1 張 PNG ── 圖片 embedding ──▶ 頁面圖片索引（FAISS）
      └─ poppler pdftotext（逐頁）── 切 chunk（記頁碼）── bge-m3 ──────────────▶ 文字索引（FAISS）

HTML/URL（僅 demo，不評測）
      ├─ PixelRAG pixelshot（Chromium）── 縱向長條 tiles ── 圖片 embedding ──▶ 頁面圖片索引
      └─ pixelshot --extract-text（整頁 innerText）── 切 chunk ── bge-m3 ──▶ 文字索引
```
- PDF：一頁 = 一個檢索單位（PixelRAG 對 PDF 不再切塊），與 MMLongBench 的 `evidence_pages` 對齊。
- PDF 文字由 poppler 的 `pdftotext` 抽取（PixelRAG 不抽 PDF 文字；poppler 已是它的依賴，不新增套件）。
- HTML/URL：單位是 tile（縱向長條），文字只有整頁一份、無法對應到 tile，因此 text 欄的命中只顯示「網頁」，**不納入評測**。pixelshot 以無 sandbox 的 Chromium 執行，只開啟可信任的網址。
- 每個子步驟都是一個 Step，記錄耗時與 token，串流到前端。

### 3.2 Query（每個 turn × 每個 method）

| 步驟 | text | image | mix |
|---|---|---|---|
| 查詢含圖片時 | `caption`：VLM 把查詢圖轉成文字描述，接在問題後 | 直接用圖（多模態 embedding 支援文字＋圖） | 兩路各自照左右處理 |
| `embed_query` | bge-m3 | 圖片 embedding 模型 | 兩者 |
| `retrieve` | top-k chunk → 映射為頁（去重保序） | top-k 頁 | 兩路頁排名用 **RRF** 融合，取 top-k |
| `generate` | VLM，context = chunk 文字 | VLM，context = 頁面截圖 | VLM，context = 頁面截圖 + 該頁文字 |

**公平性控制（三欄一致）**：同一個生成模型、同一個 prompt 模板、同一個 k（提案 k=3）、temperature=0、同一份 ingest 產物。

**追問**：每個 turn 獨立檢索與生成，不把前一輪答案放進 context。因此同一 case 內各 turn 互不影響，評測可把同一份文件的多題放進同一個 case。

### 3.3 串流事件（SSE，提案）

一個 turn 一條 SSE 連線，三種 method 的事件交錯送出，每個事件帶 `method`：

```json
{"type":"step_start","method":"image","step":"retrieve"}
{"type":"step_end","method":"image","step":"retrieve","ms":35,"tokens":{"in":0,"out":0}}
{"type":"retrieval","method":"image","pages":[{"page":2,"score":0.81,"thumb":"/cases/7/pages/2.png"}]}
{"type":"token","method":"image","delta":"第2頁"}
{"type":"done","method":"image","total_ms":4120,"tokens":{"in":1913,"out":210},"llm_calls":3}
{"type":"error","method":"text","step":"generate","message":"..."}
```
- 一欄出錯不影響其他兩欄。
- 所有事件同時寫入 SQLite，回看歷史 case 時按原樣重播（不重跑模型）。

---

## 4. 資料模型（SQLite，提案）

```
cases   (id, title, source: ui|eval, created_at)
files   (id, case_id, name, kind: pdf|html|url, origin, pages, ingest_ms, created_at)
pages   (case_id, file_id, page_no, png_path, text)
turns   (id, case_id, idx, query_text, query_image_path, created_at)
results (turn_id, method, answer, retrieved_pages_json, steps_json, tokens_in, tokens_out, total_ms, error)
```
- 索引（向量）存在 `data/cases/<id>/`，以 case 為邊界：**檢索時只載入該 case 的索引**，這是隔離的實作保證。
- 刪除檔案 → 重建該 case 的索引；刪除 case → 刪除整個目錄與資料列。

---

## 5. 前端顯示設計

### 5.1 版面

```
┌────────────┬──────────────────────────────────────────────────────────────┐
│ Cases  [+] │ Case #3  檔案: [pixelrag.pdf ✕] [+上傳檔案] [+URL]   [匯出HTML] │
│────────────│──────────────────────────────────────────────────────────────│
│ ● #3 架構圖 │ Q1: 找到架構圖  🖼 架構圖.png                                    │
│ ○ #2 表格   ├────────────────────┬────────────────────┬────────────────────┤
│ ○ #1 測試   │ 文字 RAG            │ 圖片 RAG            │ 混合 RAG            │
│ ○ eval-03  │ ✓ caption   1.5s   │ ✓ embed     0.4s   │ ✓ caption   1.4s   │
│ ○ eval-02  │ ✓ embed     0.3s   │ ✓ retrieve  30ms   │ ✓ embed     0.5s   │
│   …        │ ✓ retrieve  40ms   │   [p.2][p.3][p.7]  │ ✓ retrieve+RRF 70ms│
│            │   [p.5][p.3][p.2]  │ ⟳ generate…        │   [p.2][p.5][p.3]  │
│            │ ✓ generate  2.1s   │ 第2頁即為此架構圖▌    │ ✓ generate  3.0s   │
│            │ 第5頁描述了…         │                    │ 架構圖在第2頁，…      │
│            │ 812↑ 210↓ tok 4.0s │                    │ 2.2k↑ 240↓ tok 5.1s│
│            │──── Q2: 追問… ──────│────────────────────│────────────────────│
├────────────┴────────────────────┴────────────────────┴────────────────────┤
│            [輸入問題…]                                   [📎圖片] [送出]     │
└───────────────────────────────────────────────────────────────────────────┘
```

### 5.2 行為

| 區域 | 行為 |
|---|---|
| 左欄 case 清單 | 新到舊；`[+]` 建新 case；評測產生的 case 標 `eval-xx`；點擊載入該 case 全部歷史（重播儲存的事件）。至少可顯示 3 筆並可捲動。 |
| 檔案列 | 上傳 PDF/HTML、貼 URL；上傳後顯示 ingest 進度與耗時；`✕` 刪除檔案；`[匯出HTML]` 見 §5.3。 |
| 三欄 | 固定順序 text / image / mix；每欄：步驟清單（工具名 + 耗時，進行中顯示 ⟳）→ 命中頁縮圖（點開放大）→ 串流答案 → 合計 token 與總耗時。 |
| 追問 | 同一 case 下方接續新 turn，三欄同步延伸。 |
| 輸入列 | 文字框 + 附圖片按鈕；文字、圖片可單獨或同時送出。 |

技術：純 HTML + JS + SSE，無建置步驟。

### 5.3 靜態 demo 匯出

- 每個 case 可匯出成**單一 HTML 檔**（`exports/case-<id>.html`）：同一套版面與樣式，資料（事件紀錄）與頁面縮圖以內嵌方式放入檔案，不需後端即可打開。
- 打開時按原時間間隔重播串流效果（可切換「直接顯示全部」），可放上 GitHub Pages 當作品集展示。
- 實作方式：前端渲染只吃「事件陣列」，線上模式從 SSE 取得、離線模式從內嵌 JSON 取得——同一份程式碼。
- 評測 case 含 MMLongBench 頁面截圖（CC BY-NC），公開時需附出處，見[資料出處與授權](#資料出處與授權)。

---

## 6. 實驗設計

### 6.1 變因

| 類型 | 內容 |
|---|---|
| 自變數 | method（text / image / mix）× 輸入類型（text / image / text+image） |
| 控制變數 | 生成模型、prompt 模板、k=3、temperature=0、頁面渲染 DPI、同一份 ingest 產物 |
| 依變數 | 見 6.2 |

### 6.2 指標

| 指標 | 定義 |
|---|---|
| **Hit@k**（k=1,3,5） | top-k 檢索頁中含任一正確頁 → 1，否則 0；取平均。text method 以 chunk 所屬頁去重後計算。 |
| **MRR** | 第一個正確頁排名的倒數；未命中為 0；取平均。 |
| **答案分數** | 沿用 MMLongBench-Doc 官方 `eval_score.py` 規則（Int 相等、Float 1% 容差、Str 用 ANLS≥0.5、List 逐項）。長答案先由 judge LLM 抽出短答案（官方流程）。純圖片題無標準答案，不計此項。 |
| **延遲** | 每個 step 的耗時、檢索總時間、生成時間、turn 總時間；ingest 時間另計（每份文件一次）。 |
| **成本** | 每個 turn 的輸入／輸出 token、LLM 呼叫次數。 |

### 6.3 執行

- 每份文件一個 eval case（ingest 一次），該文件的每一題是一個 turn；10 題 × 3 method = 30 次結果。
- 延遲受網路影響，整套重跑 **3 輪**取中位數；準確度在 temperature=0 下取第 1 輪。
- judge 模型與生成模型不同家族（生成 `Qwen4-35B-A3B`，judge `gpt-oss-120b`）。

### 6.4 報告 `report.html`

輸出兩份：`data/eval/report.html`（英文）與 `data/eval/report.zh-TW.html`（繁體中文），內容相同。

1. 總表：method × 輸入類型 的 Hit@1/3/5、MRR、答案分數。
2. 效率表：各 method 的 step 耗時中位數、token 中位數；ingest 時間。
3. 逐題明細：問題、正確頁、三欄各自 top-5 頁（命中標記）、答案與分數、連到 UI 中的 eval case。
4. 限制說明：樣本數小，結論為案例觀察，不做顯著性宣稱。

---

## 7. 資料來源

### 7.1 MMLongBench-Doc（文字題來源）

- HF：`yubo2333/MMLongBench-Doc`；GitHub：`mayubo2333/MMLongBench-Doc`。135 份 PDF、1,091 題，每題有 `evidence_pages`、`evidence_sources`、`answer`、`answer_format`。
- 授權：資料 **CC BY-NC 4.0**（研究用途）。**以腳本下載，PDF 不進 repo**。

### 7.2 選題規則（提案）

1. 選 **3 份 ≤20 頁**、含圖表的 PDF（若不足，放寬到 ≤40 頁）。
2. 排除 `Not answerable` 與跨頁（`evidence_pages` 多於 1 頁）的題目。
3. 文字題 4 題：2 題 `evidence_sources` 含 Figure/Chart/Table、2 題為 Pure-text。

### 7.3 圖片題（自動產生）

- **純圖片 3 題**：從某題的證據頁抽出 PDF 內嵌圖片，取面積最大且 ≥200×200 的一張當查詢；正確頁 = 該頁。只計 Hit@k、MRR。
- **文字＋圖片 3 題**：取 Figure/Chart 類原題，附上同頁抽出的圖片；正確頁與答案沿用原題。
- 抽圖工具：poppler `pdfimages`（已是依賴）。
- 產生過程由腳本完成並輸出 `data/goldset.jsonl`，人工抽查一次。

### 7.4 黃金集格式

```json
{"id":"g01","doc_id":"xxx.pdf","input_type":"text|image|text+image",
 "question":"...", "query_image":"queries/g05.png",
 "gold_pages":[3], "answer":"18.29%", "answer_format":"Float", "source":"mmlongbench|generated"}
```

---

## 8. 技術決策

| 項目 | 狀態 | 選項 / 提案 |
|---|---|---|
| 圖片 embedding | **定案** | **OpenRouter `mongodb/voyage-multimodal-3.5`**（1024 維，$0.12/M tok）。請求格式：`input` 每項為 `{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}]}`（文字＋圖查詢時在同一個 `content` 加 `{"type":"text",...}`，實作時驗證）。2026-12-21 探測：紅／藍方塊圖各自較接近對應顏色的文字（cos 0.419 vs 0.242），確認真的讀圖；裸 `image_url` 與 Voyage 原生 `image_base64` 格式皆回 400。備選：`cohere/embed-v4`、`google/gemini-embedding-2`；免費的 `nvidia/nemotron-3.5-embed-1b:free` 探測時服務降級無法呼叫，不採用。**本機 PixelRAG 不可行（2026-12-21 實測）**：`Qwen3-VL-Embedding-2B` bf16 在 i5-13500H CPU 上峰值 4.5GB RAM、**約 310 秒/頁**（CPU 無 bf16 硬體加速）；float32 會較快但需約 9GB RAM，超過 WSL 的 7.6GB。LLM API 上**沒有可用的圖片 embedding**：`jina-embeddings-v4-vllm-code`、`embeddinggemma-2`、`embeddinggemma-300m` 對結構化圖片輸入回 400；送 data-URL 字串雖回 200，但 token 數（147～153）與純文字模型 `embeddinggemma-300m` 相同，代表是把 base64 當文字嵌入。`Qwen3-VL-Embedding-2B` 不在模型清單中。不自行微調（無 GPU，且會污染評測）。 |
| 生成模型（VLM） | **定案** | `Qwen4-35B-A3B`（三欄共用）。實作時確認可關閉推理模式（影響延遲與 token 公平性）。 |
| Judge 模型 | **定案** | `gpt-oss-120b`（與生成模型不同家族） |
| 文字 embedding | **定案** | `bge-m3`（1024 維） |
| PDF 渲染 | **定案** | PixelRAG `render_pdf`（poppler, 200 DPI, 1 頁 1 圖） |
| PDF 抽字 | **定案** | poppler `pdftotext` 逐頁 |
| HTML/URL | **定案** | PixelRAG `pixelshot`（Chromium）；僅 demo，不評測 |
| 向量儲存 | **定案** | FAISS（與 PixelRAG 相同函式庫）。每個 case 向量數 <100，用 `IndexFlatIP`（精確搜尋）；不用 PixelRAG 預設的 IVF——IVF 為百萬級資料設計，小資料下可能漏找。 |
| 前端技術 | **定案** | 純 HTML + JS + SSE，無建置步驟；同一份 HTML 也用來輸出靜態 demo（§5.3） |
| 後端 | **定案** | Python 3.12 + FastAPI；MCP 用官方 Python SDK 2.x（`MCPServer`）；PixelRAG 釘在 GitHub commit `3991036`（PyPI 0.4.0 沒有 `pixelshot --extract-text`） |
| 頁面圖片 | **定案** | `render_pdf` 輸出 JPEG（非 PNG），縮圖與匯出都用 JPEG |
| 上限 | **定案** | 單一 PDF 最多 60 頁（超過回 413）；查詢圖片最多 25MP；每次檢索取 5 頁（算 Hit@5/MRR），生成只用前 3 頁 |

### 已驗證事實（2026-12-21 探測）

- LLM API：`bge-m3` 等文字 embedding 可用；`gemma-4-*`、`Llama-4-Maverick`、`chandra-ocr-2` 可看圖；`Qwen4-35B-A3B`、`gemma-4-31B-it`、`GLM-5.3`、`Kimi-K3`、`gpt-oss-120b` 支援 tool calling。
- 本機：WSL 7.6GB RAM（Windows 主機 15.7GB）、無 GPU、16 核、docker compose 可用。

---

## 9. 驗收標準

**功能**

1. 可建立 case，上傳 PDF、HTML 檔或 URL；檔案列出、可刪除，刪除後不再被檢索到。
2. **Case 隔離**：自動測試證明在 case B 提問時，檢索結果不含 case A 的任何頁面。
3. 三種輸入（純文字、純圖片、文字＋圖片）皆可送出，三欄皆產生結果。
4. 串流：每一步顯示工具名與耗時（進行中有狀態），答案逐字出現；一欄失敗不影響其他欄。
5. 答案附 top-k 命中頁截圖縮圖（可放大）＋文字說明；同一 case 可追問，每題獨立檢索。
6. 左側 case 清單 ≥3 筆，重新整理頁面或重啟服務後仍在，點擊可完整回看（重播，不重跑模型）。

**評測**

7. 黃金集約 10 題（文字 4、純圖片 3、文字＋圖片 3），每題含正確頁；非純圖片題含標準答案。
8. 一個指令跑完 10 題 × 3 method（走與 UI 相同的 HTTP API），延遲重跑 3 輪，產出 `report.html`，依 method × 輸入類型列出 Hit@1/3/5、MRR、答案分數、各 step 延遲中位數、token。
9. 評測產生的 case（每份文件一個）出現在左側清單（`eval-xx`），可點進去逐題看過程。

**可觀測性與 demo**

10. LiteLLM UI 可依 `method`、`stage` 篩選呼叫，看到 token 與延遲。
11. 錄影腳本：3 個 case 各示範一種輸入類型，總長約 3 分鐘。
12. 任一 case 可匯出為單一 HTML 檔，離線打開能重播串流並顯示證據縮圖。

**加分**

13. Hermes Desktop 透過 MCP 對同一個 rag-api 建 case、提問並取得結果。

---

## 10. 風險

| 風險 | 影響 | 對策 |
|---|---|---|
| OpenRouter 或 voyage 服務中斷 | image / mix 兩欄失效 | 圖片 embedding 只經一個函式呼叫，可切換到備選模型（需重建索引） |
| LLM API 延遲波動 | 延遲比較失真 | 3 輪取中位數；報告標註為 API 端到端延遲 |
| MMLongBench 找不到夠短的 PDF | 選題規則需放寬 | 放寬到 ≤40 頁；ingest 時間在報告中照實呈現 |
| 樣本只有 10 題 | 結論不具統計意義 | 報告明示為案例研究，提供逐題明細 |
| LiteLLM 可能不支援 OpenRouter 多模態 embedding 轉送 | 該呼叫不在 LiteLLM UI 中 | rag-api 自行記錄 token 與耗時，報告不依賴 LiteLLM |

---

## 快速開始

需要 Docker（含 compose）。第一次建置 image 約 10 分鐘（含 Chromium 與 poppler）。

```bash
cp env.sample .env              # 填入四個變數，見「設定」
python3 -c "import secrets; print('sk-' + secrets.token_hex(24))"   # 產生 LITELLM_MASTER_KEY

docker compose up -d            # rag-api :8000、mcp :8001、litellm :4000、postgres
docker compose run --rm rag-api python -m rag_api.smoke   # 實際打一次各模型，全部 PASS 才往下
```

8000 port 被佔用時可換主機 port：`RAG_API_PORT=8080 docker compose up -d`。

| 用途 | 網址 |
|---|---|
| 平台 | http://localhost:8000 |
| LiteLLM UI（token、延遲、呼叫紀錄；以 tag `method:image`、`stage:generate` 等篩選） | http://localhost:4000/ui（帳號 `admin`，密碼為 `LITELLM_MASTER_KEY`） |
| MCP（給 Hermes 等 agent） | http://localhost:8001/mcp |

**測試**（不需要 API key，使用假的 gateway）：

```bash
docker compose run --rm --no-deps rag-api pytest -q
```

**評測**：

```bash
docker compose run --rm --no-deps rag-api python -m eval.goldset          # 下載 MMLongBench 子集，產生 data/eval/goldset.jsonl
docker compose run --rm rag-api python -m eval.run_eval --base http://rag-api:8000 --rounds 3
docker compose run --rm --no-deps rag-api python -m eval.report           # -> data/eval/report.html 與 report.zh-TW.html
```

評測建立的 case 會以 `eval` 標記出現在平台左側清單。

**查看 HTML 成果**：`report.html`、`report.zh-TW.html` 與匯出的 `case-<id>.html` 都是獨立檔案，直接用瀏覽器打開即可，不需要伺服器。在 WSL 可用 `explorer.exe data/eval/report.html`，或在 Windows 開啟 `\\wsl$\<發行版>\<路徑>\data\eval\report.html`。

**接上 Hermes（加分項）**：`hermes mcp add`，URL 填 `http://localhost:8001/mcp`。MCP 的 `ingest` / `ask` 只讀 `data/uploads/` 底下的檔案（或 http(s) 網址），請先把 PDF 放進該資料夾。

`data/` 由容器以 root 寫入；要清除時用 `docker compose run --rm --no-deps rag-api rm -rf data/cases data/rag.db`。

---

## Demo 錄影腳本

約 3 分鐘，事先 `docker compose up -d` 並確認 smoke 全 PASS。

1. **文字問題（約 1 分鐘）**：左側 `+` 建 case「PixelRAG 論文」→ 上傳 PixelRAG 論文 PDF（畫面顯示解析頁數與耗時）→ 問「PixelRAG 的架構圖在哪裡？描述它的流程」。三欄同時串流步驟與耗時，比較各欄命中的頁面縮圖，點開縮圖放大。
2. **以圖搜圖（約 1 分鐘）**：同一個 case，不輸入文字，只附上架構圖截圖送出。說明文字 RAG 需要先 `caption`（把圖轉成文字）才能檢索，對照圖片 RAG 直接以圖找頁。
3. **文字＋圖片（約 40 秒）**：附同一張圖並問「這張圖中的 embedding 步驟用什麼模型？」，看混合 RAG 的 RRF 融合結果。
4. **收尾（約 20 秒）**：切到 LiteLLM UI，用 tag `method:image` 篩選剛才的呼叫，展示 token 與延遲；回平台按「匯出HTML」，打開離線檔案展示重播。

---

## 設定

複製 `env.sample` 為 `.env` 並填入：

| 變數 | 說明 |
|---|---|
| `LLM_API_BASE` | OpenAI 相容 LLM API 端點（含 `/v1`） |
| `LLM_API_KEY` | 該端點的 API key |
| `OPENROUTER_API_KEY` | OpenRouter API key（圖片 embedding） |
| `LITELLM_MASTER_KEY` | LiteLLM proxy 的管理 key，任意 `sk-` 開頭的長隨機字串 |

`.env` 已在 `.gitignore` 中，不會被 commit。若 LiteLLM 無法轉送 OpenRouter 的多模態 embedding，可加 `IMG_EMBED_DIRECT=1` 讓 rag-api 直接呼叫 OpenRouter（該呼叫就不會出現在 LiteLLM UI）。

## 資料出處與授權

- 評測資料：**MMLongBench-Doc**（Ma et al., NeurIPS 2024 Datasets and Benchmarks），CC BY-NC 4.0，僅供研究用途。本 repo 不包含其 PDF，以腳本自行下載。
- 圖片 RAG 參考：**PixelRAG**（StarTrail-org/PixelRAG），Apache-2.0。

---

## 附錄：原始需求（2026-12-19）

目標就是想要透過hermes agent desktop來展示(demo)rag策略的有效性，我會在輸入框輸入問題以及上傳pdf或是給予html/url，然後可以同時做到解析檔案與連結，並且回答問題。

可以透過少量研究數據和report.html來報告這些rag的差異以及優缺點，包含進行rag準確度比較以及效率(latency或是檢索時間/生成時間)。

比較使用圖片rag. 文字rag, mix-rag的方法比較。
- input=text, e.g., 找到架構圖
- input=image, e.g., 架構圖.png
- input=text+image, e.g., 找到架構圖 & 架構圖.png
圖片rag可以參考pixelrag (https://github.com/StarTrail-org/PixelRAG.git)。

rag要使用的資料庫和工具也需要評估看看是否可行? 可以先使用pixelrag的少量資料10筆作驗證，我也想要可以透過自動化腳本幫我驗證這些數據並且顯示在前端平台中。

我現在是在wsl中有hermes CLI，他們是否通用?

我允許你可以多方向思考以及和判斷可行性，就是要完成我的目標。
