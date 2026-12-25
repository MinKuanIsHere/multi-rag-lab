# multi-rag-lab

[English](README.md) · **[報告](https://minkuanishere.github.io/multi-rag-lab/report.zh-TW.html)** · **[案例展示](https://minkuanishere.github.io/multi-rag-lab/)** · [設計說明](docs/design.zh-TW.md)

> **個人實驗，未經同儕審查。** 由一個人在小型公開樣本上建置與評測；數字請視為觀察，而非具統計顯著性的結論。靈感來自 [PixelRAG](https://arxiv.org/abs/2606.28344)：以頁面截圖取代抽出的文字來做檢索。

上傳 PDF、HTML 或網址，用文字、圖片或兩者提問，就能看到 **Text RAG、Image RAG 與 Mixed RAG** 並排作答，每一步都即時顯示耗時與 token。再以 MMLongBench-Doc 的 100 題評測，看哪種方法找得到正確頁面、代價又是多少。

- **報告**（學術格式，英文與繁體中文）：[線上版（繁中）](https://minkuanishere.github.io/multi-rag-lab/report.zh-TW.html)、[線上版（英文）](https://minkuanishere.github.io/multi-rag-lab/report.html) · repo 內：[`docs/report.zh-TW.html`](docs/report.zh-TW.html)、[`docs/report.html`](docs/report.html)（下載後用瀏覽器開啟）。
- **案例展示**（唯讀的平台，含 10 個評測 case，附 ground truth 重播）：[線上版](https://minkuanishere.github.io/multi-rag-lab/) · repo 內：[`docs/index.html`](docs/index.html)，單一獨立檔案。線上版只重播已記錄的執行過程；上傳檔案、新增對話、提問與即時串流需要啟動本機服務（見[快速開始](#快速開始)），介面上這些按鈕標示為 *Local only*。每個 case 另有 **Embedding map** 分頁：以 2D 顯示這份 PDF 存下的向量，以及問題和檢索到的頁面。

## 重點

10 份 PDF、100 題（每份：文字題 4、文字＋圖片題 3、純圖片題 3）；表中為 rerank 後的 Hit@1，分題型與 100 題整體（「整體」即報告摘要與 Fig 8 使用的數字）；時間與輸入 token 為每題中位數，只計各方法能執行的題目（Text RAG 無法處理沒有文字層的 PDF）。

| 方法 | 文字題 | 純圖片題 | 文字＋圖片題 | 整體（100 題） | 時間 | 輸入 token |
|---|---|---|---|---|---|---|
| Text RAG | 0.28 | 0.20 | 0.23 | 0.24 | 7.2 秒 | **3,942** |
| Image RAG | **1.00** | **0.97** | **1.00** | **0.99** | **6.9 秒** | 9,870 |
| Mixed RAG | 0.95 | **0.97** | 0.97 | 0.96 | 7.8 秒 | 10,696 |

- **在真實文件上，頁面圖片勝過抽出的文字。**10 份 PDF 中有 5 份是沒有文字層的投影片，Text RAG 完全看不到；即使在另外 5 份，Text RAG 的 Hit@1 也只有 0.48，Image RAG 為 1.00。
- **Rerank 是單一最大的提升。**讓生成模型重新排序 10 個候選頁，Hit@1 從 0.79 提升到 0.99（Image RAG）、0.74 到 0.96（Mixed）、0.34 到 0.48（Text）。reranker 需要看到頁面圖片才分得出候選頁的差別。
- **提到頁碼的問題（「Page 5」「第一頁」）現在答得出來。**向量不含頁碼，所以由規則把問題提到的頁面加入候選（依 PDF 頁碼或頁面上印的頁碼）；12 題這類問題都找到了正確頁，Image 與 Mixed RAG 在 12 題都把它排第一。
- **加入文字排名的融合沒有勝過單用 Image RAG**，即使已改良 RRF、不再懲罰沒有文字層的頁面（rerank 前 0.67 → 0.75）。
- **準確度要用 token 換，但不太花時間。**Image 與 Mixed RAG 的輸入 token 約是 Text RAG 的 2.5 倍（送給 reranker 與生成模型的頁面圖片），但每題時間差不多（約 7 秒），因為三種方法的時間主要都花在 rerank 與生成。

## 本專案的貢獻

1. **公平的並排比較平台。**三種方法共用生成模型、reranker、prompt 與 k，只有檢索與 rerank 使用的模態不同，每一步都即時串流顯示。
2. **一次執行就能分階段量測。**每個回答都記錄檢索後、頁碼感知後、rerank 後的排名，不必多跑就能看出每個階段的效果。
3. **頁碼感知**（支援印刷頁碼與跨頁排版），以及**針對沒有文字層頁面的融合改良**。
4. **成對設計的 100 題評測子集**：每題圖表題都分別以「不附圖」與「附證據圖」提問，純圖片題以回答的頁碼計分。

## 運作方式

![檢索流程：離線時每個上傳檔案建成文字索引與圖片索引；線上時每種方法只查自己的索引，再加入問題提到的頁面、rerank 並回答](docs/figures/pipeline.svg)

**圖 1.** 不論輸入類型，每種方法只查自己的索引：Text RAG 查文字索引（查詢圖片先轉成 caption），Image RAG 查圖片索引，Mixed RAG 兩者都查並以 reciprocal rank fusion 融合。

![系統架構：rag-api 內的工具與儲存、LiteLLM proxy，以及其後的模型](docs/figures/system.svg)

**圖 2.** 一個 FastAPI 服務（rag-api）負責 ingest、三種流程與每個對話的儲存；所有模型呼叫都經過 LiteLLM，記錄 token 與延遲。模型：Qwen4-35B-A3B（caption、rerank、回答）、bge-m3（文字 embedding）、gpt-oss-120b（評測用評分模型）在 H100 以 vLLM 提供；voyage-multimodal-3.5（圖片 embedding）經 OpenRouter API。

## 案例

以下三題取自[案例展示](https://minkuanishere.github.io/multi-rag-lab/)，每種輸入類型一題。每一欄是一種方法，由上到下依序是：
- 各步驟與耗時。
- 正確頁是否排第一（括號內為 rerank 前的名次）。
- 排名前 5 的頁面，正確頁以綠框標示。
- 回答與分數。
- 成本：輸入↑ / 輸出↓ token、時間、模型呼叫次數。

![文字題，投影片沒有文字層：Text RAG 顯示 no text found 就停止，Image 與 Mixed RAG 把第 1 頁排第一並答出 2](docs/figures/case-text.jpg)

**圖 3. 文字題，文件沒有文字層**（`case_10`，d10-q01）。這份投影片是匯出成圖片的，Text RAG 沒有文字可以搜尋，立刻停止。Image 與 Mixed RAG 一開始把 logo 所在的頁面排在第 3 名，rerank 後排到第 1，兩者都正確數出 2 個黑色箭頭。

![文字＋圖片題：三種方法都把第 12 頁排第一，但只有 Image 與 Mixed RAG 從圖中的公車讀出 179](docs/figures/case-text-image.jpg)

**圖 4. 文字＋圖片題：找到頁面還不夠**（`case_06`，d06-q06）。三種方法都把第 12 頁排第一。Text RAG 只看得到頁面文字，文字裡列了兩條路線（179 與 199），所以它的回答被判定為無法回答。Image 與 Mixed RAG 看得到頁面圖片，從圖中的公車讀出 179。代價是它們用的輸入 token 是 Text RAG 的 2.4 到 3 倍。

![純圖片題：查詢是一張裁切的照片；Image 與 Mixed RAG 答出第 1 頁，Text RAG 只把它排在第 5 名，沒有答出來](docs/figures/case-image.jpg)

**圖 5. 純圖片題：「這張圖在哪一頁？」**（`case_06`，d06-q08）。查詢圖片是從第 1 頁截出的歡迎看板，答案就是頁碼。Text RAG 先把圖片轉成 caption 再搜尋，第 1 頁只排到第 5 名，不在送給生成模型的前 3 頁內。Image 與 Mixed RAG 都把第 1 頁排第一，並回答「Page 1」。

## 快速開始

需要 Docker（含 compose）。

```bash
cp env.sample .env      # LLM_API_BASE、LLM_API_KEY、OPENROUTER_API_KEY、LITELLM_MASTER_KEY
docker compose up -d    # 平台 :8000 · LiteLLM UI :4000/ui · MCP :8001/mcp
docker compose run --rm rag-api python -m rag_api.smoke    # 確認每個模型都能回應
```

開啟 http://localhost:8000，按 **New chat**，把 PDF 拖到右側欄後提問。模型在 `.env` 設定（`GEN_MODEL`、`JUDGE_MODEL`、`TEXT_EMBED_MODEL`、`IMG_EMBED_MODEL`）。

重現評測（會下載 MMLongBench-Doc 的 PDF、花用 API token，約一小時）：

```bash
docker compose run --rm --no-deps rag-api python -m eval.goldset
docker compose run --rm rag-api python -m eval.run_eval --rounds 3
docker compose run --rm --no-deps rag-api python -m eval.report      # -> docs/report.html
docker compose run --rm rag-api python -m eval.question_vectors      # 選用、付費：Embedding map 分頁需要的問題向量
docker compose run --rm --no-deps rag-api python -m eval.embedding_map   # 選用，需要上一行的結果
docker compose run --rm --no-deps rag-api python -m eval.showcase    # -> docs/index.html
```

架構、資料模型、設定、已知問題與完整設計：[docs/design.zh-TW.md](docs/design.zh-TW.md)。

## 引用

```bibtex
@misc{multiraglab2026,
  author       = {MinKuanIsHere},
  title        = {multi-rag-lab: Text, Image and Mixed Retrieval-Augmented Generation on Uploaded Documents --
                  A Personal Experiment},
  year         = {2026},
  howpublished = {\url{https://github.com/MinKuanIsHere/multi-rag-lab}},
  note         = {Personal experiment report, not peer-reviewed}
}
```

Image RAG 方法沿用 PixelRAG 的做法，請一併引用：

```bibtex
@article{wang2026pixelrag,
  title   = {PixelRAG: Web Screenshots Beat Text for Retrieval-Augmented Generation},
  author  = {Wang, Y. and Li, Z. and Wang, Z. and Teiletche, P. and Jin, L. and Zaharia, M. and Gonzalez, J. E. and Min, S.},
  journal = {arXiv preprint arXiv:2606.28344},
  year    = {2026}
}
```

## 資料來源與授權

- 程式碼：**MIT**（[LICENSE](LICENSE)）。第三方部分沿用原授權：`eval/mmlb_score.py`（移植，Apache-2.0）與 `web/vendor/` 內的函式庫（marked：MIT；DOMPurify：MPL-2.0 或 Apache-2.0）。
- 評測資料：**MMLongBench-Doc**（Ma et al., NeurIPS 2024 Datasets and Benchmarks），CC BY-NC 4.0，限研究用途。PDF 以腳本下載，不包含在本 repo；案例展示中的頁面縮圖為低解析度並標註來源。
- 答案評分移植自 MMLongBench-Doc `eval/eval_score.py`（Apache-2.0）。頁面渲染使用 **PixelRAG**（StarTrail-org/PixelRAG，Apache-2.0）。
