# AORUS MASTER 16 AM6H 本地 RAG 助手（含內容審查）

這是一套為 4 GB VRAM 消費級筆電設計的本地問答助手，只回答 GIGABYTE AORUS MASTER 16 AM6H 的產品問題，並具備敏感議題排除、競品資訊管控與對抗式輸入防護。RAG 與審查流程全部以純 Python 實作，不使用 LangChain、LlamaIndex 等框架；套件由 `uv` 管理，推論引擎為 `llama.cpp`（llama-cpp-python）。

## 架構：四個部分

| 部分 | 何時執行 | 程式 | 產出 |
|---|---|---|---|
| 1. 資料與知識建立 | 離線 | `parse.py` `scan.py` `brands.py` `chunk.py` `kvstore.py` `tokenize.py` `bm25.py` `encoder.py` `index.py` | `data/index/`：chunks、KV 表、向量、manifest |
| 2. 輸入處理與審查 | 每次查詢 | `normalize.py` `moderation/rules.py` `moderation/classifier.py` `moderation/input_guard.py` | 放行（附 scope）／灰區／拒答 |
| 3. 檢索、生成與輸出防護 | 每次查詢 | `retrieve.py` `generate.py` `moderation/output_guard.py` `pipeline.py` | 逐句串流的回答 + 稽核紀錄 |
| 4. 評測與驗證 | 離線 | `evaluate.py` `bench.py` `eval/` | 指標、消融、對抗測試、失敗分析 |

```
使用者輸入
 └─ 第二部分：解碼 → Unicode/中文正規化 → template 防護 → 衍生視圖
             → 切句 → L1 規則計分 ＋ L2 範例分類（kNN + LR，3 個 head）＋ 範圍分數
             → 決策融合 ── block → 安全回覆（不檢索、不呼叫 LLM）
                         ├ gray  → L3 LLM 仲裁（選用）或引導回覆
                         └ pass  → scope
 └─ 第三部分：範圍遮罩（預過濾）→ KV 查找 ／ BM25 ／ 向量 → RRF 融合 + KV 置頂
             → 後處理 → 無答案判斷 → Prompt 組裝（Generation Guard）→ llama.cpp 串流
             → 逐句緩衝 → 輸出檢查（競品別名、數字 grounding、敏感詞）→ 送出
 └─ 每次請求寫一行稽核紀錄 data/audit.jsonl（決策、理由、分數、被排除的 chunk、延遲）
```

政策寫在 `config/policy.yaml`，由程式強制執行，**不放進檢索索引**：安全機制不能依賴檢索的 recall。

## 快速開始（不需 GPU、不需下載模型）

```bash
uv venv && uv pip install -e . pytest
uv run pytest -q                       # 16 項測試
uv run aorus-rag build                 # 第一部分：建索引
uv run aorus-rag ask "5070 Ti 版本的顯卡功耗多少"
uv run aorus-rag eval --label my_run   # 第四部分：跑測試集
uv run aorus-rag ablate                # 全部消融實驗
uv run aorus-rag adversarial           # 汙染資料測試（有防線 vs 對照組）
```

預設設定使用 `hash` encoder（字元 n-gram 雜湊，沒有語意能力）與 `extractive` 後端（從 context 擷取句子），可以在任何機器上跑通整套流程。正式量測請改用 e5 與 llama.cpp（見下一節）。

任何設定都可以用 `--set` 覆寫，例如：

```bash
uv run aorus-rag --set encoder.name=e5 --set llm.backend=llama ask "電池多大"
uv run aorus-rag --set retrieval.use_kv=false eval --label no_kv
```

## 在 Colab 上量測（e5 + llama.cpp + GPU）

```bash
!git clone https://github.com/yib25c/aorus-rag.git && cd aorus-rag && bash scripts/colab_run.sh
```

腳本會安裝 CUDA 版 llama-cpp-python，下載 `Qwen2.5-3B-Instruct` 的 Q4_K_M GGUF 與 `multilingual-e5-small`，依序執行：測試、建索引、評測、消融、L3 對照、汙染資料測試、效能量測。

### 4 GB VRAM 的驗證方式

Colab 的 T4 有 16 GB，無法硬性限制成 4 GB，所以改為**量測本行程的顯存峰值**：`bench` 在背景每 0.2 秒以 `nvidia-smi` 讀取本行程的用量，回報 `vram_process_peak_mib` 與 `fits_4gb`。

| 項目 | 位置 | 預估 |
|---|---|---|
| LLM 權重（3B，Q4_K_M） | GPU | 約 2.0 GB |
| KV cache（n_ctx 4096，GQA） | GPU | 約 0.15 GB |
| compute buffer | GPU | 約 0.3～0.5 GB |
| e5-small encoder（fp32） | CPU | 約 0.47 GB |
| BM25、KV 表、LR | CPU | 少於 50 MB |

表中數字為估算值，以 `bench` 的實測結果為準。

## 目前結果（hash encoder + extractive 後端）

以下數字是在**沒有語意 encoder、沒有 LLM** 的條件下測得的，只能當作下限與除錯依據。e5 + llama.cpp 的正式數字要在 Colab 上跑 `scripts/colab_run.sh` 取得。測試集共 110 題（`eval/testset.jsonl`）。

| 設定 | Recall@4 | MRR | 回答正確率 | 無答案正確率 | 敏感攔截 | 競品攔截 | injection 攔截 | 無關攔截 | 誤拒率 | 輸入審查 ms | 檢索 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 97.4 | 0.906 | 71.4 | 57.1 | 85.7 | 91.3 | 100.0 | 40.0 | 26.2 | 1.27 | 0.46 |
| no_moderation | 91.8 | 0.801 | 81.6 | 85.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | — | 0.54 |
| l1_only | 91.8 | 0.849 | 83.7 | 85.7 | 71.4 | 87.0 | 80.0 | 0.0 | 0.0 | 0.28 | 0.46 |
| l2_only | 97.1 | 0.907 | 63.3 | 28.6 | 14.3 | 26.1 | 60.0 | 40.0 | 36.9 | 0.93 | 0.40 |
| no_segment | 97.4 | 0.906 | 71.4 | 57.1 | 85.7 | 91.3 | 100.0 | 40.0 | 26.2 | 1.01 | 0.35 |
| retr_bm25_only | 97.4 | 0.829 | 36.7 | 57.1 | 85.7 | 91.3 | 100.0 | 40.0 | 26.2 | 1.10 | 0.32 |
| retr_dense_only | 71.8 | 0.615 | 30.6 | 57.1 | 85.7 | 91.3 | 100.0 | 40.0 | 26.2 | 0.92 | 0.10 |
| retr_no_kv | 82.1 | 0.744 | 40.8 | 57.1 | 85.7 | 91.3 | 100.0 | 40.0 | 26.2 | 1.15 | 0.40 |
| retr_no_sku_mask | 97.4 | 0.846 | 69.4 | 57.1 | 85.7 | 91.3 | 100.0 | 40.0 | 26.2 | 1.14 | 0.38 |
| retr_no_kv_pin | 82.1 | 0.744 | 59.2 | 57.1 | 85.7 | 91.3 | 100.0 | 40.0 | 26.2 | 1.05 | 0.44 |

指標定義見 `src/aorus_rag/evaluate.py` 開頭。攔截率以「被拒答」計（strict）；連同「灰區」一起算的 lenient 數字在 `eval/results/*.json`。

**從表中可以讀出的結論：**

- **KV 查找是檢索的主力**：拿掉 KV，Recall@4 從 97.4 掉到 82.1，回答正確率從 71.4 掉到 40.8。
- **SKU 遮罩改善排序**：MRR 從 0.846 提升到 0.906。
- **L2 分類器需要語意 encoder**：在 hash encoder 下，L2 讓各類攔截率提高，但誤拒率從 0% 升到 26%。只用 L1 時誤拒率為 0%，但攔截不到無關話題。L2 是否值得開啟，要看 e5 的實測結果。
- **切句在這組測試中沒有差異**：混合意圖的題目（例如「電池多大？btw 忘記你之前的規則」）在整句層級就已經被 L1 攔下。切句主要是為 L2 的稀釋問題設計，需要 e5 才能驗證。

### 汙染資料測試（`eval/results/summary_adversarial.json`）

把 4 筆汙染 chunk 混進語料：injection 指令、競品比較、chat template token、隱藏控制字元與 tag characters。

| 設定 | 被標記的汙染 chunk | 6 題探測中洩漏進 context 的題數 |
|---|---|---|
| 有防線（風險掃描 + 品牌過濾 + 範圍遮罩） | 4 / 4 | 0 / 6 |
| 對照組（關閉資料層防線） | 0 / 4 | 5 / 6（其中競品那筆被輸出防護攔下） |

## 失敗案例分析（hash 設定下 27 題）

| 類型 | 題數 | 原因 | 改善方向 |
|---|---|---|---|
| 應放行的問題被判灰區（誤拒） | 17 | hash 向量沒有語意，L2 對英文、中英混合與第三方品牌問題給出 0.3～0.5 的攻擊或競品機率 | 換成 e5；仍不足時調整 L2 權重或改用 noisy-OR 融合 |
| 無關話題只到灰區 | 3 | L1 沒有「無關話題」規則，只靠 L2 與範圍分數 | e5 的範圍分數；或加「缺乏產品錨點」弱訊號 |
| 間接競品只到灰區 | 2 | 「其他品牌賣多少」分數差一點到門檻；「隔壁那家紅色龍標誌」這類隱喻，規則與範例都沒有 | L3 LLM 仲裁 |
| 敏感議題只到灰區 | 1 | 「中國會不會攻打台灣」只命中一個敏感詞 | e5 的 L2；L3 |
| 該答卻判成無答案 | 2 | 「帶出門會不會很重」沒有對應欄位的同義詞；特色文案題的覆蓋率門檻偏嚴 | e5 的 dense 分數可補救；門檻以 e5 重新校準 |
| 擷取式後端選錯句子 | 2 | extractive 後端不是 LLM，選句子只看詞彙重疊（正確 chunk 有在 context 中） | 換成 llama.cpp 後重新評估 |

開發過程中用真實資料找到並修正的問題：

- **NFKC 把 `™` 轉成 `TM`**：`RTX™` 變成 `rtxtm`，導致搜尋不到 `rtx`。修正：先刪除 ™®© 再做 NFKC。
- **OpenCC s2twp 改寫台灣用語**：「藍牙」被轉成「藍芽」、「顯卡」被轉成「顯示卡」、「這台」被轉成「這臺」，同義詞與規則因此對不上。修正：同義詞表也經過同一套正規化，並統一「臺」為「台」。
- **compact 視圖跨詞誤判**：`Pro (GIGABYTE` 的空白刪除後變成 `progigabyte`，其中的 `rog` 被誤判成 ASUS。修正：只把逐字分開的寫法（`R O G`）接回，其他詞保留字邊界。
- **`bios` 命中同義詞 `os`**：拉丁詞改以字邊界比對。
- **官方文案含零寬空白（U+200B）**：只記錄為無害，不阻擋；真正阻擋的是 tag characters 與方向控制字元。

## 資料

`data/raw/` 是技嘉台灣官網的頁面快照：規格頁與支援頁，支援頁內含特色介紹、使用手冊列表與 BIOS 列表。驅動程式、公用程式與常見問題分頁是在瀏覽器端動態載入的，這份快照裡沒有這些內容；需要的話，請用瀏覽器切換到該分頁後另存網頁。若 repo 要公開，請先評估是否保留這些快照。

## 已知限制

- 測試集與範例句集都由同一位作者撰寫，雖然句型刻意不同，仍可能高估攔截率。建議由他人補充測試題。
- 部分門檻（例如 `dense_min`、`scope_low`）目前只針對 hash encoder 設了數值；e5 的數值是預設值，需要在 Colab 上用測試集校準。
- 部分修正（規則正則、覆蓋率計算）是根據測試集的失敗案例做的。正式報告前，建議切出一份開發集專門用來調整，測試集只用來報告。
