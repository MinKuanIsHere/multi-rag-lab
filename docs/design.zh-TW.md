# multi-rag-lab — 設計說明

[English](design.md) · [回到 README](../README.zh-TW.md)（英文版為主要版本，本檔為繁體中文版）

一個自建的網頁 agent 平台：上傳 PDF / HTML / URL，輸入文字、圖片或兩者的問題，**同時用文字 RAG、圖片 RAG、混合 RAG 三種方法回答**，即時串流每一步的工具與耗時，並用公開資料集的小型評測量化三者的差異。

> 版本：v0.4：每種方法都會 rerank 候選頁（listwise，三種方法用同一個模型）；問題提到頁碼（「page 5」「第一頁」）時，該頁會加入候選；混合 RAG 不再把沒有文字層的頁面排到後面；評測擴充為 10 份 PDF、100 題。v0.3 加入了以 env 設定模型、三張共用圖、overview 頁與淺色／深色主題。見[快速開始](#快速開始)；設計與實作計畫在 [docs/superpowers/](superpowers/)。
> 技術決策見 §8。

## 目錄

- [目標](#目標)
- [1. 名詞](#1-名詞)
- [2. 固定流程](#2-固定流程pipelines)
- [3. 架構](#3-架構)
- [4. 資料模型](#4-資料模型sqlite)
- [5. 前端顯示設計](#5-前端顯示設計)
- [6. 實驗設計](#6-實驗設計)
- [7. 資料來源](#7-資料來源)
- [8. 技術決策](#8-技術決策)
- [9. 驗收標準](#9-驗收標準)
- [10. 風險](#10-風險)
- [結果](#結果)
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
3. 頁碼感知與 listwise rerank 分別讓各方法的檢索改變多少？

### 要做

- 仿 Open WebUI 的網頁前端：左側為 overview 頁、報告與對話紀錄，中間三欄並排三種 RAG、串流顯示步驟與耗時，右側為每個對話的檔案欄。
- 每種方法先檢索 10 個候選頁，加入問題提到的頁面（「page 5」「第一頁」），再由生成模型 rerank 後回答。
- 每個 case 的檔案與索引互相隔離；同一個 case 內可追問，每題獨立檢索。
- 答案除文字外，附命中頁面的截圖（可以直接以圖回答）。
- RAG 服務與前端解耦：同一服務提供 HTTP（給前端／評測）與 MCP（給任何 agent）。
- LiteLLM 作為所有模型呼叫的閘道，用它的 UI 呈現 token、延遲、呼叫統計。
- 一鍵評測腳本：MMLongBench-Doc 子集 + 自動產生的圖片題，輸出 `report.html`。
- 一個唯讀的單一 HTML 展示版（專案、報告、評測 case），放上 GitHub Pages。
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

## 2. 固定流程（Pipelines）

![檢索流程：離線時每個上傳檔案建成文字索引與圖片索引；線上時每種方法只查自己的索引，再加入問題提到的頁面、rerank 並回答](figures/pipeline.svg)

### 2.1 Ingest（上傳時執行一次，三種 method 共用產物）

- PDF：一頁 = 一個檢索單位（PixelRAG 對 PDF 不再切塊），與 MMLongBench 的 `evidence_pages` 對齊。
- PDF 文字由 poppler 的 `pdftotext` 抽取（PixelRAG 不抽 PDF 文字；poppler 已是它的依賴，不新增套件）。
- HTML/URL：單位是 tile（縱向長條），文字只有整頁一份、無法對應到 tile，因此 text 欄的命中只顯示「網頁」，**不納入評測**。pixelshot 以無 sandbox 的 Chromium 執行，只開啟可信任的網址。
- 每個子步驟都是一個 Step，記錄耗時與 token，串流到前端。

### 2.2 Query（每個 turn × 每個 method）

不論輸入類型，每種方法只查自己的索引：

| | 文字輸入 | 圖片輸入 | 文字＋圖片輸入 |
|---|---|---|---|
| **文字 RAG**（文字索引） | 問題 → 文字 embedding | 由生成模型為圖片寫 caption → 文字 embedding；圖片本身不會進入文字索引 | 問題 + caption → 文字 embedding |
| **圖片 RAG**（圖片索引） | 問題 → 多模態 embedding，與頁面圖片比對 | 圖片 → 多模態 embedding | 問題與圖片 → 一個多模態 embedding |
| **混合 RAG**（兩個索引） | 以上兩者，以 RRF 融合 | 文字端用 caption、圖片端用圖片，再融合 | 以上兩者，以 RRF 融合 |

逐步說明：

| 步驟 | text | image | mix |
|---|---|---|---|
| 查詢含圖片時 | `caption`：VLM 把查詢圖轉成文字描述，接在問題後 | 直接用圖（多模態 embedding 支援文字＋圖） | 兩路各自照左右處理 |
| `embed_query` | bge-m3 | 圖片 embedding 模型 | 兩者 |
| `retrieve` | chunk → 映射為頁，取 10 個候選 | 前 10 頁 | 兩路頁排名（各取前 20）用 **RRF** 融合；沒有文字層（少於 50 字元）的頁面，缺少的文字排名以其圖片排名補上 |
| 頁碼感知 | 問題提到的頁面（「page 5」「p. 5」「slide 5」「第五頁」）排到候選最前面：本對話每份 PDF 的第 N 頁，以及頁首／頁尾印著 N 的頁面（跨頁排版會印兩個頁碼） | 同左 | 同左 |
| `rerank` | 生成模型以一次呼叫排序 10 個候選，看的是**文字** | ……看的是**圖片** | ……看的是**圖片＋文字** |
| `generate` | VLM，context = 前 3 頁文字 | VLM，context = 前 3 頁截圖 | VLM，context = 前 3 頁截圖 + 該頁文字 |

**公平性控制（三欄一致）**：同一個生成模型、同一個 reranker（就是生成模型）、同一套 prompt 模板、同樣的候選數（`RERANK_N = 10`）、同一個 k（3 頁給生成模型，5 頁算指標）、temperature=0、同一份 ingest 產物。每種方法的 reranker 只看自己的模態；候選以 `[candidate i]` 標示，從不用頁碼。

**為什麼頁碼感知是規則而不是檢索**：向量不含頁碼，「解析第一頁」轉成向量後不會特別接近任何一頁。這條規則只負責加入候選，排序仍由 rerank 決定。印刷頁碼也很重要：d01-q01 問的是「Page 5」，證據卻在 PDF page 4，那是一個頁尾同時印著 4 和 5 的跨頁；這條規則會把 PDF 第 5 頁和 PDF page 4 都加入候選。

**追問**：每個 turn 獨立檢索與生成，不把前一輪答案放進 context。因此同一 case 內各 turn 互不影響，評測可把同一份文件的多題放進同一個 case。

### 2.3 串流事件（SSE）

一個 turn 一條 SSE 連線，三種 method 的事件交錯送出，每個事件帶 `method`：

```json
{"type":"step_start","method":"image","step":"retrieve"}
{"type":"step_end","method":"image","step":"retrieve","ms":35,"tokens":{"in":0,"out":0}}
{"type":"retrieval","method":"image","stage":"retrieve","pages":[{"page_id":12,"page_no":2,"score":0.81,"thumb":"/cases/7/pages/12.jpg"}]}
{"type":"retrieval","method":"image","stage":"page_ref","refs":[3],"pages":[...]}
{"type":"retrieval","method":"image","stage":"rerank","pages":[...]}
{"type":"rerank_fallback","method":"image"}
{"type":"token","method":"image","delta":"第2頁"}
{"type":"done","method":"image","total_ms":4120,"tokens":{"in":1913,"out":210},"llm_calls":3}
{"type":"error","method":"text","step":"generate","message":"..."}
```
- 一欄出錯不影響其他兩欄。
- 所有事件同時寫入 SQLite，回看歷史 case 時按原樣重播（不重跑模型）。

---

## 3. 架構

### 3.1 架構圖

![系統架構：rag-api 內的工具與儲存、LiteLLM proxy，以及其後的模型](figures/system.svg)

### 3.2 元件與職責

| 元件 | 職責 | 不做 |
|---|---|---|
| **Web UI** | overview 頁、報告、對話紀錄、含進度的上傳、提問、三欄串流顯示 | 不直接呼叫模型 |
| **rag-api** | 唯一的業務邏輯：ingest、三條 pipeline、儲存、SSE 串流 | 不含 agent 迴圈（固定流程） |
| **LiteLLM** | 統一模型閘道；記錄每次呼叫的 token、延遲、metadata；提供 Admin UI | — |
| **圖片 embedding** | OpenRouter `voyage-multimodal-3.5`：把頁面截圖／查詢圖片轉向量 | — |
| **評測腳本** | 讀黃金集 → 透過 HTTP 建 case、上傳、提問 → 計分 → `report.html` | 不走任何 UI 以外的捷徑 |
| **mcp**（加分，圖中未畫） | 以 MCP 工具（`create_case`、`ingest`、`ask`）提供同一個核心，給 Hermes Desktop 等 agent 使用 | — |

**解耦原則**：rag-api 對前端只暴露 HTTP/SSE、對 agent 只暴露 MCP；換前端或換 agent 不改 rag-api。

### 3.3 部署（docker compose）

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
- 服務只綁定 127.0.0.1：這些服務沒有驗證，且會花用 API token。

---

## 4. 資料模型（SQLite）

```
cases   (id, title, source: ui|eval, created_at)
files   (id, case_id, name, kind: pdf|html|url, origin, size_bytes, pages, ingest_ms,
         status: ingesting|ready|failed, progress, error, created_at)
pages   (case_id, file_id, page_no, png_path, text)
turns   (id, case_id, idx, query_text, query_image_path, created_at)
results (turn_id, method, answer, retrieved_pages_json, steps_json, tokens_in, tokens_out, total_ms, error)
```
- 索引（向量）存在 `data/cases/<id>/`，以 case 為邊界：**檢索時只載入該 case 的索引**，這是隔離的實作保證。
- 刪除檔案 → 重建該 case 的索引；刪除 case → 刪除整個目錄與資料列。

---

## 5. 前端顯示設計

### 5.1 版面（仿 Open WebUI，淺色或深色）

```
┌─ 左（可收合）────────┬──────────────── 中間 ─────────────────┬─ 右（可收合）────────┐
│ multi-rag-lab   ◐ «  │ case_02_0e94…                [Files «] │ Files             »  │
│ ◆ multi-rag-lab      │ 09:15  According to the chart on p.14… │ 0e94….pdf         ×  │
│ ◆ Report             │ Ground truth: p.14 · answer "21%"      │ 1.3 MB · 15 pages    │
│ [+ New chat]         │ ┌ Text RAG ─┬ Image RAG ┬ Mixed RAG ┐  │ ready · 10.8s        │
│ History              │ │ steps     │ steps     │ steps     │  │                      │
│   pixelrag-paper.pdf │ │ × 未進前5 │ ✓ 第1名   │ × 未進前5 │  │ paper.pdf            │
│   case_01_… [eval]   │ │ 縮圖      │ 縮圖      │ 縮圖      │  │ … indexing 48/289    │
│   case_02_… [eval]   │ │ markdown  │ markdown  │ markdown  │  │                      │
│   …                  │ └───────────┴───────────┴───────────┘  │ [拖曳 PDF/HTML 到此] │
│                      │ (🖼) 輸入問題…                   Send  │ [Browse] [+ URL]     │
└──────────────────────┴────────────────────────────────────────┴──────────────────────┘
```

（介面文字為英文。）

### 5.2 行為

| 區域 | 行為 |
|---|---|
| 左側欄 | 可收合。「multi-rag-lab」（**overview 頁**：目的、重點、三張圖、模型、結果圖表、實例、發現與限制、使用方式）、「Report」（學術格式報告，英文／繁中切換）、「+ New chat」，以及 **History**：所有對話新到舊，評測 case 帶 `eval` 標記。◐／☀ 按鈕切換淺色與深色。 |
| 主題 | 預設跟隨系統設定，按下切換鈕後記住選擇（`localStorage`）。圖表、架構圖與報告在兩種主題下都放在白色卡片上。 |
| 對話畫面 | 每個問題顯示時間戳、問題、查詢圖片與輸入類型標籤（`text`、`image`、`text-image`）；三欄固定順序 text / image / mix，各有步驟（工具名 + 耗時，執行中顯示 `…`，含 `rerank`）、rerank 後的命中頁縮圖（點開放大；由頁碼感知加入的頁面標示 `page ref`）、以 markdown 呈現的答案（經 DOMPurify 過濾）、token 與總耗時。追問接在下方。 |
| 評測 case | 另顯示 **Ground truth**（正確頁、標準答案），每欄「✓ gold at rank N」或「× gold not in top 5」（rerank 改變了正確頁位置時，另顯示「(retrieval: M)」）、正確頁縮圖加綠框、答案分數與評分模型抽出的答案。只顯示第 1 輪。 |
| 輸入框 | 只接受文字及／或圖片（只放圖片 = 以圖搜圖）。 |
| 右側欄 | 可收合，只在對話畫面出現：本對話的檔案，顯示大小、頁數、處理時間，解析中顯示即時進度（rendering → text i/N → indexing i/N）；可按鈕或拖曳上傳 PDF/HTML、加入 URL；失敗的檔案會留著並顯示錯誤，直到手動刪除。 |
| 新對話標題 | 第一個問題；若先上傳檔案，則為檔名。 |

技術：純 HTML + JS + SSE，無建置步驟；marked、DOMPurify 放在 `web/vendor/`。

### 5.3 唯讀展示版（GitHub Pages）

- `python -m eval.showcase` 產生**單一獨立檔案** `docs/index.html`（約 11 MB）：同一套介面的靜態模式，內含 overview 頁、中英兩份報告與 10 個評測 case（第 1 輪，含 ground truth），縮圖為 400 px 的 JPEG data URI（只在 embedding map 出現的頁面為 320 px）。
- 對話、上傳、URL、New chat 皆停用，上方橫幅寫明「Read-only showcase — live chat runs locally」。點開 case 會依原時間重播（可按「Show all」直接顯示全部）。
- 每個評測 case 有兩個分頁：**Answers**（重播，預設）與 **Embedding map**（`#case=5&tab=map`），說明見下。
- 不包含自己開的對話。評測縮圖來自 MMLongBench（CC BY-NC 4.0），橫幅註明出處。

**交給模型的頁面文字。** Answers 分頁的 Text RAG 與 Mixed RAG，縮圖下方有一個預設收合的區塊，依 rerank 後的名次列出模型作答時讀到的 3 頁文字，與送出的內容逐字相同（純文字，包含 `[p.N]` 標籤）。重播時在 `generate` 步驟開始時出現。

- 區塊也會寫明只看文字看不出來的事：沒有文字的頁面、Mixed RAG 被切到 3,000 個字元的頁面、Mixed RAG 同時收到的圖片，以及 Text RAG 在附圖題收到的 caption（評測沒有記錄，所以無法顯示）。沒有文字層的 case 改成顯示一句說明。
- 文字由紀錄的 rerank 名次重建，使用 `rag_api/pipelines.py` 的 `answer_text`，也就是 pipeline 本身使用的函式，每頁每種方法只存一次。
- `python -m eval.showcase --check` 會用假的模型執行 pipeline 的作答步驟，把送出的訊息與 `docs/index.html` 比對，有任何差異時 exit code 為 1。它不呼叫任何 API，並在 `rag.db` 的暫存複本上執行。
- 本機即時模式不顯示這個區塊。

**Embedding map。** 顯示這份 PDF 存進 vector store 的向量：文字索引一點是一個 chunk，圖片索引一點是一頁。兩者是不同的向量空間，所以分成兩張圖。10 題問題以星號表示；選到的那一題連線到評測檢索到的前 5 頁並標上名次，正確頁加圓環。下方表格列出紀錄的相似度與 rerank 後的名次。

- **數字來源**：名次、前 5 名相似度與 rerank 順序都來自紀錄的事件。評測沒有記錄問題的向量，所以由 `eval.question_vectors` 用與 pipeline 相同的組合邏輯重算一次（2026-12-25，只跑一次）。沒有附圖的問題，重算的相似度與紀錄相差在 0.0001 以內。附圖的問題在文字索引需要 caption，caption 是重新產生的，相似度最多相差 0.05，頁面上有註明。
- **位置**：`eval.embedding_map` 用 t-SNE（numpy，固定 seed）排列圓點。星號放在「周圍的點最符合該題最相似的點」的位置。
- **2D 距離不等於相似度**：離星號最近的 5 點中，屬於最相似 5 點的比例為 60.5%（文字索引，chunk 超過 5 個的 4 份文件，40 題）與 71.8%（圖片索引，100 題）。星號位置就是以這個比例最大為目標選出來的，所以它描述的是這張圖，不是獨立的驗證；只用 t-SNE 的目標函數時約為 49% 與 60%。頁面直接寫出這些比例，並說明以名次和相似度為準。
- `python -m eval.embedding_map --check` 會比對 `docs/index.html` 與資料庫，有任何差異時 exit code 為 1。
- 這個分頁需要 `data/eval/embedding_map.json`；沒有這個檔案或在本機即時模式時不會顯示。

---

## 6. 實驗設計

### 6.1 變因

| 類型 | 內容 |
|---|---|
| 自變數 | method（text / image / mix）× 輸入類型（text / image / text+image）；檢索階段（檢索 → 頁碼感知 → rerank），在同一次執行中記錄 |
| 控制變數 | 生成模型、reranker、prompt 模板、候選數、k=3、temperature=0、頁面渲染 DPI、同一份 ingest 產物 |
| 依變數 | 見 6.2 |

### 6.2 指標

| 指標 | 定義 |
|---|---|
| **Hit@k**（k=1,3,5） | top-k 檢索頁中含任一正確頁 → 1，否則 0；取平均。text method 以 chunk 所屬頁去重後計算。 |
| **MRR** | 第一個正確頁排名的倒數；未命中為 0；取平均。 |
| **答案分數** | 沿用 MMLongBench-Doc 官方 `eval_score.py` 規則（Int 相等、Float 1% 容差、Str 用 ANLS≥0.5、List 逐項）。長答案先由 judge LLM 抽出短答案（官方流程）。純圖片題問「這張圖在哪一頁」，標準答案是正確的 PDF 頁碼（Int）。 |
| **各階段 Hit@1** | 檢索後、頁碼感知後、rerank 後的 Hit@1（混合 RAG 另有 plain RRF），取自同一次執行記錄的各階段排名。 |
| **成對效果** | 同一批題目，文字題 vs 文字＋圖片題的 Hit@1 與答案分數。 |
| **延遲** | 每個 step 的耗時、檢索總時間、生成時間、turn 總時間；ingest 時間另計（每份文件一次）。 |
| **成本** | 每個 turn 的輸入／輸出 token、LLM 呼叫次數。 |

### 6.3 執行

- 每份文件一個 eval case（ingest 一次），名稱為 `case_01_<文件>` … `case_10_<文件>`；該文件的每一題是一個 turn；100 題 × 3 method = 每輪 300 筆結果。
- 延遲受網路影響，整套重跑 **3 輪**取中位數；準確度在 temperature=0 下取第 1 輪。
- judge 模型與生成模型不同家族（生成 `Qwen4-35B-A3B`，judge `gpt-oss-120b`）。

### 6.4 報告 `report.html`

輸出兩份：`data/eval/report.html`（英文）與 `data/eval/report.zh-TW.html`（繁體中文），內容相同，採學術報告格式並標明為未經同儕審查的個人實驗：結構化摘要；1 Introduction；2 Methods（2.1 檢索方法：Figure 1 流程圖與 Table 2 輸入 × 方法對照；2.2 實作：Figure 2 系統架構圖與含存取方式的模型表；資料集、設計、指標、實驗設定、可重現性）；3 Results（Table 6–8 與內嵌 SVG 圖；3.3 另有 Hit@1 對 token 與時間的取捨圖、各階段 Hit@1、Hit@k 曲線、每答對一題的 token、各步驟時間堆疊圖、各文件熱圖、正確頁排名分布與成對的圖片效果）；4 Discussion；5 Limitations；6 Conclusion；How to cite；經網路查核的編號參考文獻；Appendix A 逐題結果。平台內的「Report」頁也會顯示。

---

## 7. 資料來源

### 7.1 MMLongBench-Doc（文字題來源）

- HF：`yubo2333/MMLongBench-Doc`；GitHub：`mayubo2333/MMLongBench-Doc`。135 份 PDF、1,091 題，每題有 `evidence_pages`、`evidence_sources`、`answer`、`answer_format`。
- 授權：資料 **CC BY-NC 4.0**（研究用途）。**以腳本下載，PDF 不進 repo**。

### 7.2 選題規則

1. 選 **10 份 ≤60 頁**（平台上限）的 PDF，圖表類題目多的優先。
2. 排除 `Not answerable` 與跨頁（`evidence_pages` 多於 1 頁）的題目。
3. 文件要符合條件：有 3 題圖表類題目且證據頁有可抽出的圖片、還有第 4 題，另外還要有 3 個有圖片的頁面。不足 10 份時，腳本會停下並說明有幾份符合。

### 7.3 每份文件 10 題（成對設計）

- **文字題 4 題**：3 題圖表類 + 1 題純文字（沒有則用第 4 題圖表類）。
- **文字＋圖片 3 題**：同樣 3 題圖表類題目，附上證據頁最大的圖片；正確頁與答案相同，以 `pair` 對應到文字題。兩者比較可以單獨看出「附上圖片」的效果。
- **純圖片 3 題**：另外 3 頁的最大圖片；問題是「這張圖在哪一頁？」，答案是該頁碼。
- 抽圖：poppler `pdfimages`，≥200×200 px，略過 soft mask 與近乎單色的圖。輸出 `data/eval/goldset.jsonl` 與 `data/eval/queries/`。

### 7.4 黃金集格式

```json
{"id":"d01-q05","doc_id":"xxx.pdf","input_type":"text|image|text+image","pair":"d01-p1",
 "question":"...", "query_image":"queries/xxx-p3.png",
 "gold_pages":[3], "answer":"18.29%", "answer_format":"Float", "source":"mmlongbench|generated"}
```

---

## 8. 技術決策

| 項目 | 狀態 | 選項 / 提案 |
|---|---|---|
| 圖片 embedding | **定案** | **OpenRouter `mongodb/voyage-multimodal-3.5`**（1024 維，$0.12/M tok）。請求格式：`input` 每項為 `{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}]}`（文字＋圖查詢時在同一個 `content` 加 `{"type":"text",...}`，實作時驗證）。2026-12-21 探測：紅／藍方塊圖各自較接近對應顏色的文字（cos 0.419 vs 0.242），確認真的讀圖；裸 `image_url` 與 Voyage 原生 `image_base64` 格式皆回 400。備選：`cohere/embed-v4`、`google/gemini-embedding-2`；免費的 `nvidia/nemotron-3.5-embed-1b:free` 探測時服務降級無法呼叫，不採用。**本機 PixelRAG 不可行（2026-12-21 實測）**：`Qwen3-VL-Embedding-2B` bf16 在 i5-13500H CPU 上峰值 4.5GB RAM、**約 310 秒/頁**（CPU 無 bf16 硬體加速）；float32 會較快但需約 9GB RAM，超過 WSL 的 7.6GB。LLM API 上**沒有可用的圖片 embedding**：`jina-embeddings-v4-vllm-code`、`embeddinggemma-2`、`embeddinggemma-300m` 對結構化圖片輸入回 400；送 data-URL 字串雖回 200，但 token 數（147～153）與純文字模型 `embeddinggemma-300m` 相同，代表是把 base64 當文字嵌入。`Qwen3-VL-Embedding-2B` 不在模型清單中。不自行微調（無 GPU，且會污染評測）。 |
| 生成模型（VLM） | **定案** | `Qwen4-35B-A3B`（預設，見[選擇模型](#選擇模型)；三欄共用）。實作時確認可關閉推理模式（影響延遲與 token 公平性）。 |
| Judge 模型 | **定案** | `gpt-oss-120b`（與生成模型不同家族） |
| 文字 embedding | **定案** | `bge-m3`（1024 維） |
| PDF 渲染 | **定案** | PixelRAG `render_pdf`（poppler, 200 DPI, 1 頁 1 圖） |
| PDF 抽字 | **定案** | poppler `pdftotext` 逐頁 |
| HTML/URL | **定案** | PixelRAG `pixelshot`（Chromium）；僅 demo，不評測 |
| 向量儲存 | **定案** | FAISS（與 PixelRAG 相同函式庫）。每個 case 向量數 <100，用 `IndexFlatIP`（精確搜尋）；不用 PixelRAG 預設的 IVF——IVF 為百萬級資料設計，小資料下可能漏找。 |
| Rerank | **定案** | PixelRAG 本身沒有 rerank（只檢索一次）。這裡每種方法都用生成模型，以一次 listwise 呼叫 rerank `RERANK_N = 10` 個候選（`rag_api/config.py`），頁面圖片以 768 px 送出。LLM API 也有文字 cross-encoder `BGE-Reranker-V2-M3`，但為了讓三種方法共用同一個 reranker 而不採用。兩邊的 API 都沒有能讀圖的 reranker。 |
| 頁碼感知 | **定案** | 以規則辨識「page / p. / pg / slide N」與「第 N 頁」（阿拉伯或中文數字）；印刷頁碼取自頁面文字第一行的最後一個 token，以及最後一行的第一個與最後一個 token。 |
| 前端技術 | **定案** | 純 HTML + JS + SSE，無建置步驟；同一份 HTML 也用來輸出靜態 demo（§5.3）。以 CSS 變數支援淺色與深色主題，method 顏色在兩種主題各有驗證過的色階。 |
| 後端 | **定案** | Python 3.12 + FastAPI；MCP 用官方 Python SDK 2.x（`MCPServer`）；PixelRAG 釘在 GitHub commit `3991036`（PyPI 0.4.0 沒有 `pixelshot --extract-text`） |
| 頁面圖片 | **定案** | `render_pdf` 輸出 JPEG（非 PNG），縮圖與展示版都用 JPEG |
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
7. 左右兩側欄皆可收合；左側提供 overview 頁、報告與對話紀錄。
8. 右側欄列出本對話的檔案（大小、頁數、處理時間、即時進度）；上傳立即回應，解析在背景進行。
9. 每個問題顯示時間戳；答案以過濾過的 markdown 呈現。
10. 評測 case 顯示 ground truth、各方法正確頁排名與答案分數；自己開的對話不顯示。

**評測**

11. 黃金集為 10 份 PDF、100 題（每份：文字 4、與文字題成對的文字＋圖片 3、純圖片 3），每題含正確頁與標準答案（純圖片題為頁碼）。
12. 一個指令跑完 100 題 × 3 method（走與 UI 相同的 HTTP API），延遲重跑 3 輪，記錄每個檢索階段，產出學術格式報告（英文與繁體中文），參考文獻經查核。
13. 評測產生的 case（每份文件一個）出現在 History，可點進去逐題看過程。

**可觀測性與 demo**

14. LiteLLM UI 可依 `method`、`stage` 篩選呼叫，看到 token 與延遲。
15. 錄影腳本：3 個 case 各示範一種輸入類型，總長約 3 分鐘。
16. 唯讀單一檔案展示版（`docs/index.html`）不需後端即可在 GitHub Pages 開啟。

**加分**

17. Hermes Desktop 透過 MCP 對同一個 rag-api 建 case、提問並取得結果。

---

## 結果

結果與從結果得到的發現見 [README](../README.zh-TW.md#重點)；所有由資料計算的表格與圖表見[報告](report.zh-TW.html)。這裡不再重複，以免內容過時。

---

## 10. 風險

| 風險 | 影響 | 對策 |
|---|---|---|
| OpenRouter 或 voyage 服務中斷 | image / mix 兩欄失效 | 圖片 embedding 只經一個函式呼叫，可切換到備選模型（需重建索引） |
| LLM API 延遲波動 | 延遲比較失真 | 3 輪取中位數；報告標註為 API 端到端延遲 |
| 符合條件的 MMLongBench PDF 不足 | 湊不到 10 份文件 | 文件上限 60 頁；不足時題目集腳本會停下並說明有幾份符合，不會自行放寬 |
| LLM API 串流卡住 | 單一題或整個評測卡住（曾讓評測停約 130 分鐘） | 每種方法的執行上限 180 秒（`METHOD_TIMEOUT_S`），逾時記為錯誤；評測每題跑完就寫檔 |
| 只有 10 份文件、100 題 | 小的差異不具統計意義 | 報告明示為案例研究，提供逐題明細；以成對設計看圖片效果 |
| Rerank 增加 token 與時間 | 回答變慢、變貴 | 逐階段、逐步驟量測，報告呈現取捨 |
| LiteLLM 可能不支援 OpenRouter 多模態 embedding 轉送 | 該呼叫不在 LiteLLM UI 中 | rag-api 自行記錄 token 與耗時，報告不依賴 LiteLLM |

### 已知問題（v0.4）

最終審查發現、留待之後版本處理的問題；除下列說明外，都不影響已報告的結果。

- **Rerank fallback 次數是下限。**只計算完全讀不到 JSON 排序的回覆；像 `{"ranking": []}` 或含非數字項目的回覆會沿用原順序但不計入，而 `true` 會被當成第 1 個候選。
- **rerank 回覆含巢狀 JSON**（`{"ranking": [...], "why": {...}}`）時無法解析，沿用原順序（有計入）。
- **問題提到的頁面排在候選最前面。**頁碼感知階段可能讓 rerank 前的 Hit@1 下降；rerank 回覆無法解析時，該頁會維持第一，這時是規則而不是 reranker 決定排序。
- **overview 重點文字**：即使沒有任何方法提升，仍會顯示「Rerank helped X most」（這次評測三種方法都有提升）。
- **階段統計**：只要某方法有一筆（未出錯的）結果缺少某個階段，該方法的整個階段就不列入，例如兩個階段之間程式中斷時。
- **候選為空時仍會呼叫 rerank**（目前的流程不會發生）。
- **印刷頁碼**只讀第一行的最後一個 token，以及最後一行的頭尾 token；頁碼印在其他位置的版面會漏掉。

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

評測建立的 case 會以 `eval` 標記出現在 History；報告會出現在平台的「Report」頁。

**展示版（GitHub Pages）**：

```bash
docker compose run --rm --no-deps rag-api python -m eval.figures         # -> docs/figures/*.svg（架構圖；模型名稱取自 env）
docker compose run --rm rag-api python -m eval.question_vectors          # 只有 embedding map 需要；付費，已完成的題目會略過
docker compose run --rm --no-deps rag-api python -m eval.embedding_map   # -> data/eval/embedding_map.json（免費）
docker compose run --rm --no-deps rag-api python -m eval.showcase        # -> docs/index.html（單一檔案，約 11 MB）
docker compose run --rm --no-deps rag-api python -m eval.embedding_map --check
docker compose run --rm --no-deps rag-api python -m eval.showcase --check
```

commit `docs/index.html` 後，到 GitHub：Settings → Pages → Deploy from a branch → `main`、資料夾 `/docs`。

**查看 HTML 成果**：`docs/index.html`、`report.html`、`report.zh-TW.html` 都是獨立檔案，直接用瀏覽器打開即可，不需要伺服器。在 WSL 可用 `explorer.exe docs/index.html`，或在 Windows 開啟 `\\wsl$\<發行版>\<路徑>\docs\index.html`。

**接上 Hermes（加分項）**：`hermes mcp add`，URL 填 `http://localhost:8001/mcp`。MCP 的 `ingest` / `ask` 只讀 `data/uploads/` 底下的檔案（或 http(s) 網址），請先把 PDF 放進該資料夾。

`data/` 由容器以 root 寫入；要清除時用 `docker compose run --rm --no-deps rag-api rm -rf data/cases data/rag.db`。

---

## Demo 錄影腳本

約 3 分鐘，事先 `docker compose up -d` 並確認 smoke 全 PASS。

1. **文字問題（約 1 分鐘）**：按「+ New chat」→ 把 PixelRAG 論文 PDF 拖到右側欄（看 rendering → text → indexing 進度，完成後顯示大小、頁數與耗時）→ 問「PixelRAG 的架構圖在哪裡？描述它的流程」。三欄同時串流步驟與耗時，比較各欄命中的頁面縮圖，點開縮圖放大。
2. **頁碼（約 30 秒）**：問「解析第一頁」。向量不含頁碼，單靠檢索找不到第 1 頁；頁碼感知規則會把它加入候選（標示 `page ref`），rerank 再把它排到三欄的第一位。
3. **以圖搜圖（約 1 分鐘）**：同一個對話，不輸入文字，只附上架構圖截圖送出。說明文字 RAG 需要先 `caption`（把圖轉成文字）才能檢索，對照圖片 RAG 直接以圖找頁；回答會先給頁碼。
4. **文字＋圖片（約 40 秒）**：附同一張圖並問「這張圖中的 embedding 步驟用什麼模型？」，比較各欄的 `rerank` 耗時。
5. **收尾（約 20 秒）**：打開「multi-rag-lab」overview 頁（架構圖、重點、實例；點其中一個「Open this case」展示 ground truth 與排名），按 ◐ 切換主題，再到 Report 頁，最後切到 LiteLLM UI 用 tag `method:image` 篩選，展示 token 與延遲。

---

## 設定

複製 `env.sample` 為 `.env` 並填入：

| 變數 | 說明 |
|---|---|
| `LLM_API_BASE` | OpenAI 相容 LLM API 端點（含 `/v1`） |
| `LLM_API_KEY` | 該端點的 API key |
| `OPENROUTER_API_KEY` | OpenRouter API key（圖片 embedding） |
| `LITELLM_MASTER_KEY` | LiteLLM proxy 的管理 key，任意 `sk-` 開頭的長隨機字串 |

`.env` 已在 `.gitignore` 中，不會被 commit。若 LiteLLM 無法轉送 OpenRouter 的多模態 embedding，可加 `IMG_EMBED_DIRECT=1` 讓 rag-api 直接呼叫 OpenRouter（該呼叫就不會出現在 LiteLLM UI）。`RAG_API_PORT` 可改平台的主機埠。

### 選擇模型

四個模型都是 LiteLLM 的模型字串，寫在 `.env`（皆可省略，以下為預設值）：

| 變數 | 預設 | 用途 |
|---|---|---|
| `GEN_MODEL` | `openai/Qwen4-35B-A3B` | 三種方法的生成、查詢圖片的 caption（必須能讀圖） |
| `JUDGE_MODEL` | `openai/gpt-oss-120b` | 評測時抽出答案 |
| `TEXT_EMBED_MODEL` | `openai/bge-m3` | 文字 embedding |
| `IMG_EMBED_MODEL` | `openrouter/mongodb/voyage-multimodal-3.5` | 圖片與文字＋圖片 embedding |

`openai/<name>` 是 `LLM_API_BASE` 上的模型；`openrouter/<vendor>/<name>` 是 OpenRouter 上的模型。平台、報告、overview 頁與方法圖顯示時會去掉這個前綴。修改後重啟，並重建相依的產出：

```bash
docker compose up -d --force-recreate litellm rag-api mcp
docker compose run --rm rag-api python -m rag_api.smoke     # 確認每個模型都能回應
```

換 embedding 模型後，既有索引就失效了：請重新上傳檔案（或刪掉對話重建）。比較結果前，重跑評測與 `python -m eval.figures`。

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
