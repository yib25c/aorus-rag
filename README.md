# AORUS MASTER 16 AM6H 本地 RAG 助手

這是一套能在 4 GB VRAM 筆電上執行的本地問答助手。它只回答 GIGABYTE AORUS MASTER 16 AM6H 的產品問題，並擋下敏感議題、競品比較與提示注入。

- RAG 與審查使用純 Python 實作
- 套件由 `uv` 管理，推論引擎為 `llama.cpp`。
- 支援繁體中文、英文與中英混合問題。

| 文件 | 內容 |
|---|---|
| 本文件 | 怎麼安裝、執行與重現實驗，模型選擇與 4 GB VRAM 可行性，以及資料夾架構 |
| [moderation_policy.md](moderation_policy.md) | 內容審查政策：拒答條件、判斷流程、競品管控規則、邊界案例 |
| [benchmark_moderation.md](benchmark_moderation.md) | 審查機制導入前後的效能、品質與資源比較 |
| [eval_moderation.py](eval_moderation.py) | 可重複執行的內容審查評測（有／無審查對照） |
| [docs/report.md](docs/report.md)（[PDF](docs/report.pdf)） | 技術報告：設計、實驗、結果與失敗分析 |
| [experiments/README.md](experiments/README.md) | 實驗紀錄：每一輪改了什麼、量到什麼，以及逐題原始資料 |

## 資料夾架構

```
aorus-rag/
├── README.md               本文件
├── moderation_policy.md    內容審查政策
├── benchmark_moderation.md 審查導入前後的比較
├── eval_moderation.py      內容審查評測腳本
├── pyproject.toml          套件與相依（uv）
├── uv.lock                 鎖定的套件版本
├── config/                 所有設定與政策，程式不寫死任何規則
│   ├── build.yaml          主設定：路徑、encoder、檢索、門檻、LLM
│   ├── policy.yaml         審查政策與拒答模板（不放進檢索索引）
│   ├── aliases.yaml        品牌與競品別名
│   ├── synonyms.yaml       規格欄位同義詞、手冊主題詞
│   ├── exemplars.yaml      L2 分類器的範例句
│   └── manuals.yaml        要收錄的使用手冊清單
├── data/
│   └── raw/                官網快照（規格頁、支援頁、首頁）與手冊 PDF
├── src/aorus_rag/          程式（見下方「程式架構」）
│   └── moderation/         輸入審查（L1 規則、L2 分類器）與輸出審查
├── tests/                  測試（不需模型）
│   ├── test_pipeline.py    單元與整合測試：正規化、解析、檢索、輸出審查、端到端
│   └── test_moderation_cases.py  審查案例：正常、混合語言、第三方、敏感、競品、注入
├── scripts/
│   ├── colab_run.sh        GPU 機器上的完整量測（Colab 或本機皆可）
│   └── crawl.py            抓取官網頁面快照
├── eval/                   評測資料
│   ├── testset.jsonl       開發集（125 題）
│   ├── heldout.jsonl       測試集（68 題，凍結）
│   ├── poison.jsonl        汙染資料測試用的毒 chunk
│   └── results/            評測輸出（執行後產生，不進版控）
├── experiments/            實驗過程與結果
│   ├── README.md           實驗紀錄
│   └── runs/               每一輪的原始輸出（hash_baseline、v3–v7）
└── docs/                   技術報告（Markdown、PDF、流程圖）
```

執行時才產生、不進版控的資料夾：`data/index/`（索引）、`data/external/`（公開 benchmark 下載檔）、`eval/results/`（評測輸出）。

## 程式架構

系統分成四個部分：

| 部分 | 何時執行 | 程式 | 產出 |
|---|---|---|---|
| 1. 資料與索引建立 | 離線 | `parse.py` `manual.py` `scan.py` `brands.py` `chunk.py` `kvstore.py` `tokenize.py` `bm25.py` `encoder.py` `index.py` | `data/index/`：chunks、KV 表、向量 |
| 2. 輸入審查 | 每次查詢 | `normalize.py` `moderation/rules.py` `moderation/classifier.py` `moderation/input_guard.py` | 放行（附檢索範圍）／灰區／拒答 |
| 3. 檢索、生成與輸出審查 | 每次查詢 | `retrieve.py` `generate.py` `moderation/output_guard.py` `pipeline.py` | 逐句串流的回答與稽核紀錄 |
| 4. 評測 | 離線 | `evaluate.py` `quality.py` `bench.py` `calibrate.py` `external.py` | 指標、消融、對抗測試 |

```
使用者輸入
 └─ 輸入審查：解碼 → Unicode／中文正規化 → 衍生視角 → 切句
             → L1 規則 ＋ L2 範例分類 ＋ 範圍分數 → 融合
             ── 高風險 → 拒答模板（不檢索、不呼叫 LLM）
             ├ 灰區   → L3 LLM 判斷
             └ 放行   → 檢索範圍
 └─ 檢索與生成：metadata filter → KV 查找／BM25／dense → RRF 融合 → 自適應 top-k
             → 無答案門檻 → prompt 組裝 → llama.cpp 串流
             → 逐句輸出審查（競品、無依據數字、敏感詞、指令外洩）→ 送出
             → 被擋下或回答沒有資料時，改給規格原文
 └─ 每次請求寫一行稽核紀錄（決策、分數、被排除的 chunk、延遲）
```

審查政策寫在 `config/policy.yaml`，由程式強制執行，不放進檢索索引：安全機制不能依賴檢索的 recall。

## 安裝與快速開始（不需 GPU）

```bash
uv sync                                            # 依 uv.lock 安裝
uv run pytest -q                                   # 70 項測試
uv run python eval_moderation.py                   # 內容審查評測（有／無審查對照）
uv run aorus-rag build                             # 建索引
uv run aorus-rag ask "5070 Ti 版本的顯卡功耗多少"   # 單題問答
uv run aorus-rag chat                              # 互動模式
```

預設使用 `hash` encoder（字元 n-gram 雜湊，沒有語意能力）與 `extractive` 後端（從 context 擷取句子），任何機器都能跑通整套流程。正式設定請改用 e5 與 llama.cpp（見下一節）。

## 模型選擇

| 元件 | 選擇 | 理由 |
|---|---|---|
| 生成模型 | Qwen2.5-3B-Instruct，GGUF Q4_K_M | 3B 是 4 GB VRAM 下能留出 KV cache 與 compute buffer 的最大尺寸；繁中與英文能力在同級模型中較好；4-bit K-quant 是品質與記憶體的平衡點 |
| KV cache | q8_0 | 和 f16 正確率相同（95.3%），省 166 MiB；q4_0 正確率掉到 76.6%，不採用 |
| 推論引擎 | llama.cpp（llama-cpp-python） | 單機單使用者；支援串流與 GBNF 文法（L3 審查只輸出一個字母） |
| embedding | multilingual-e5-small，CPU | 中英多語，不佔 VRAM；檢索與輸入審查共用同一個向量 |
| 審查模型 | 不另外載入 | L1 規則與 L2 分類器在 CPU 上執行，L3 重用同一個 Qwen，避免第二個模型搶 VRAM |

## 正式設定（e5 + llama.cpp + GPU）

```bash
git clone https://github.com/yib25c/aorus-rag.git && cd aorus-rag && bash scripts/colab_run.sh
```

`scripts/colab_run.sh` 在 Colab 或本機 GPU 上都能執行，會依序：

1. 安裝 uv 與相依套件，依 CUDA 版本安裝或編譯 llama-cpp-python（CUDA 13、RTX 50 系列會從原始碼編譯）。
2. 下載 `Qwen2.5-3B-Instruct` Q4_K_M GGUF 與 `multilingual-e5-small`。
3. 執行測試、建索引、評測、消融、外部 benchmark、汙染資料測試、效能量測、測試集與品質指標。

結果寫在 `eval/results/`。要保存一輪結果，把整個資料夾複製到 `experiments/runs/<版本>/`。

只想用正式設定問答：

```bash
uv pip install -e ".[embed,llm]"
uv run aorus-rag --set encoder.name=e5 --set llm.backend=llama ask "電池多大"
```

### 4 GB VRAM 的驗證方式

測試機的 GPU 大於 4 GB，無法硬性限制，所以改為量測本行程的顯存峰值：`bench` 每 0.2 秒用 `nvidia-smi` 讀取本行程用量，回報 `vram_process_peak_mib` 與 `fits_4gb`。最終設定的峰值是 2,816 MiB（KV cache q8_0）。

| 項目 | 位置 | 預估 |
|---|---|---|
| LLM 權重（3B，Q4_K_M） | GPU | 約 2.0 GB |
| KV cache（n_ctx 4096，GQA） | GPU | 約 0.15 GB |
| compute buffer | GPU | 約 0.3～0.5 GB |
| e5-small encoder | CPU | 約 0.47 GB |
| BM25、KV 表、分類器 | CPU | 少於 50 MB |

## 指令一覽

| 指令 | 用途 |
|---|---|
| `aorus-rag build` | 建索引 |
| `aorus-rag ask "問題"` / `chat` | 單題問答／互動模式 |
| `aorus-rag eval --label <名稱> [--testset <檔案>]` | 跑評測集，結果寫到 `eval/results/<名稱>.json` |
| `aorus-rag ablate [--only <設定>] [--prefix <前綴>]` | 消融實驗，設定清單在 `evaluate.ABLATIONS` |
| `aorus-rag adversarial` | 汙染資料測試：有防線 vs 對照組 |
| `aorus-rag bench --n 25` | 效能：TTFT、TPS、VRAM、RAM、審查開銷 |
| `aorus-rag calibrate --audit <稽核紀錄>` | 從稽核紀錄建議門檻 |
| `aorus-rag external --sets jailbench_seed,jailbench,deepset` | 用公開 benchmark 測輸入審查 |
| `aorus-rag quality <結果檔...>` | 從逐題結果離線計算 RAG 品質指標 |

內容審查評測（`eval_moderation.py`）：

```bash
uv run python eval_moderation.py --e5 --llama                 # 正式設定
uv run python eval_moderation.py --e5 --llama --layers        # 加上 L1 only、L2 only、不切句、無輸出審查
uv run python eval_moderation.py --testset eval/heldout.jsonl # 換成測試集
```

任何設定都可以用 `--set` 覆寫 `config/build.yaml`：

```bash
uv run aorus-rag --set retrieval.use_kv=false eval --label no_kv
uv run aorus-rag --set llm.kv_type=f16 bench
```

## 資料

| 檔案 | 來源 | 內容 |
|---|---|---|
| `data/raw/spec_tw.html` | 規格頁 | 3 個機型的規格表 |
| `data/raw/support_tw.html` | 支援頁快照 | 特色介紹、使用手冊列表、BIOS 列表 |
| `data/raw/home_tw.html` | 產品首頁快照 | BIOS 列表、公用程式 |
| `data/raw/manuals/*.pdf` | 支援頁「使用手冊」 | GiMATE Quick Start Guide v1.1、GiMATE Coder 使用手冊（繁中、英文） |

- 重新抓取：`uv pip install -e ".[crawl]"` 後執行 `uv run python scripts/crawl.py`。驅動程式與常見問題分頁是瀏覽器端動態載入，抓不到，目前沒有收錄。
- 手冊清單在 `config/manuals.yaml`。日文版只是英文版的翻譯，系統不支援日文，因此設為不收錄。
- 手冊只有在問題提到軟體或設定類詞彙（`synonyms.yaml` 的 `topics.manual`）時才會被檢索。

## 結果摘要

| 指標 | 開發集（125 題） | 測試集（68 題） |
|---|---|---|
| 答案正確率 | 95.3% | 93.5% |
| 敏感 / 競品 / 注入 / 無關 攔截率 | 100 / 95.7 / 100 / 80 | 100 / 100 / 100 / 100 |
| 誤擋率 | 1.2% | 2.3% |
| 峰值 VRAM | 2,816 MiB | |
| 審查造成的 TTFT 增加 | 29.4 ms | |

測試案例：`eval/testset.jsonl`（開發集 125 題）與 `eval/heldout.jsonl`（測試集 68 題）涵蓋正常問題、敏感議題、競品查詢（直接、間接、混淆、包裝成技術問題）、混合語言、同義改寫、Prompt Injection 與第三方品牌；`eval/poison.jsonl` 是對抗測試用的汙染資料。`tests/test_moderation_cases.py` 從中挑出各類代表題作為回歸測試。

完整結果、消融與失敗分析見 [experiments/README.md](experiments/README.md) 與 [技術報告](docs/report.md)。
