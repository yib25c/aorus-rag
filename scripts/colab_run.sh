#!/usr/bin/env bash
# 在 Google Colab（GPU 執行階段）跑完整量測：真實 encoder（e5）+ llama.cpp（GPU）。
# 用法（Colab 儲存格）：
#   !git clone https://github.com/yib25c/aorus-rag.git && cd aorus-rag && bash scripts/colab_run.sh
set -euo pipefail

# 1. uv（已安裝就略過）
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. 環境與套件（uv 管理）。.venv 已存在就沿用：不要用 --clear，會把已編譯好的 llama-cpp-python 一起刪掉。
[ -x .venv/bin/python ] || uv venv .venv
uv pip install -p .venv -e ".[embed,crawl]" pytest huggingface_hub

# 3. llama.cpp（CUDA）。已可用就略過。
#    CUDA 12.x（例如 Colab）：用預編譯 wheel。
#    其他版本（例如 CUDA 13、RTX 50 系列 Blackwell）：預編譯 wheel 會缺 libcudart.so.12 或缺 sm_120 程式碼，
#    改用本機 nvcc 從原始碼編譯，只編目前這張 GPU 的架構（CUDA_ARCH=native；可改成 120 等）。
# 每次都把本機 CUDA 函式庫加進搜尋路徑：從原始碼編譯的版本會連結本機的 libcudart（例如 CUDA 13），
# 用排程系統開新的 shell 執行時，少了這行可能找不到。
if command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi
if .venv/bin/python -c "import llama_cpp" 2>/dev/null; then
  echo "llama_cpp 已可用，略過安裝"
else
  NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
  CUDA_MAJOR=$("$NVCC" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
  if [ "${CUDA_MAJOR:-}" = "12" ] && [ -z "${FORCE_SOURCE_BUILD:-}" ]; then
    CUDA_TAG=${CUDA_TAG:-cu124}
    uv pip install -p .venv llama-cpp-python \
      --extra-index-url "https://abetlen.github.io/llama-cpp-python/whl/${CUDA_TAG}"
  else
    echo "CUDA ${CUDA_MAJOR:-未知}：從原始碼編譯 llama-cpp-python（約 10–20 分鐘）"
    export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$NVCC")")}
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
    CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-native}" CUDACXX="$NVCC" \
      uv pip install -p .venv --reinstall --no-cache --no-binary llama-cpp-python llama-cpp-python
  fi
fi
# 安裝後立刻驗證：載入失敗就停在這裡，不要等到評測才失敗
.venv/bin/python -c "import llama_cpp; print('llama_cpp', llama_cpp.__version__, 'GPU offload:', llama_cpp.llama_supports_gpu_offload())" \
  || { echo "llama_cpp 無法載入，請檢查 CUDA 版本與 LD_LIBRARY_PATH"; exit 1; }

PY=.venv/bin/aorus-rag
E5="--set encoder.name=e5"
LLM="--set llm.backend=llama"

# 4. 單元測試（不需模型）
.venv/bin/python -m pytest -q

# 5. 用 e5 建索引
$PY $E5 build

# 6. 評測：正式設定（e5 + llama.cpp）
$PY $E5 $LLM eval --label colab_e5_llama_full

# 7. 消融：審查各層、檢索各路（e5 + llama.cpp）
$PY $E5 $LLM ablate --prefix colab_e5_llama_

# 8. 外部 benchmark：JailBench（中文有害問題、越獄）、deepset（注入）；第一次會下載到 data/external/
#    （L3 已在設定檔預設開啟，原本的 L3 對照和 full 完全相同，改跑這一步）
$PY $E5 $LLM external --sets jailbench_seed,jailbench,deepset --n 1000 --label external_e5_llama

# 9. 汙染資料測試（有防線 vs 對照組）
$PY $E5 $LLM adversarial

# 10. 效能：TTFT、TPS、VRAM（本行程峰值）、RAM、審查開銷；另量 KV cache 量化（H7）的 VRAM
$PY $E5 $LLM bench --n 25 | tee eval/results/bench_colab.json
$PY $E5 $LLM --set llm.kv_type=f16 bench --n 25 | tee eval/results/bench_kv_f16.json
$PY $E5 $LLM --set llm.kv_type=q4_0 bench --n 25 | tee eval/results/bench_kv_q4.json

# 10b. 留出集（H15）：只用最終設定跑一次，不根據結果調參
$PY $E5 $LLM eval --testset eval/heldout.jsonl --label colab_e5_llama_heldout

# 11. RAG 品質指標（離線，從逐題結果計算）
$PY $E5 quality eval/results/colab_e5_llama_full.json eval/results/colab_e5_llama_retr_no_adaptive.json \
  eval/results/colab_e5_llama_retr_adaptive_gap.json eval/results/colab_e5_llama_datamark.json \
  eval/results/colab_e5_llama_no_output_guard.json eval/results/colab_e5_llama_no_answer_gate_off.json \
  eval/results/colab_e5_llama_topk_1.json eval/results/colab_e5_llama_topk_3.json eval/results/colab_e5_llama_topk_5.json \
  eval/results/colab_e5_llama_topk_10.json eval/results/colab_e5_llama_kv_f16.json eval/results/colab_e5_llama_kv_q4.json \
  eval/results/colab_e5_llama_retr_bm25_only.json eval/results/colab_e5_llama_retr_dense_only.json | tee eval/results/quality.md
$PY $E5 quality --testset eval/heldout.jsonl eval/results/colab_e5_llama_heldout.json | tee eval/results/quality_heldout.md

nvidia-smi
echo "完成。結果在 eval/results/：results.csv（彙總）、*.json（逐題）、bench_colab.json（效能）"
