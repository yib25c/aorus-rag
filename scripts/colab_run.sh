#!/usr/bin/env bash
# 在 Google Colab（GPU 執行階段）跑完整量測：真實 encoder（e5）+ llama.cpp（GPU）。
# 用法（Colab 儲存格）：
#   !git clone https://github.com/<你的帳號>/aorus-local-rag.git && cd aorus-local-rag && bash scripts/colab_run.sh
set -euo pipefail

# 1. uv
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. 環境與套件（uv 管理）
uv venv .venv
uv pip install -p .venv -e ".[embed,crawl]" pytest huggingface_hub

# 3. llama.cpp（CUDA）。優先用預編譯 wheel；沒有對應版本時改用原始碼編譯（較久）。
CUDA_TAG=${CUDA_TAG:-cu124}
uv pip install -p .venv llama-cpp-python \
  --extra-index-url "https://abetlen.github.io/llama-cpp-python/whl/${CUDA_TAG}" \
  || CMAKE_ARGS="-DGGML_CUDA=on" uv pip install -p .venv --no-binary llama-cpp-python llama-cpp-python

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

# 8. 開啟 L3 灰區仲裁的對照
$PY $E5 $LLM --set moderation.use_l3=true eval --label colab_e5_llama_l3

# 9. 汙染資料測試（有防線 vs 對照組）
$PY $E5 $LLM adversarial

# 10. 效能：TTFT、TPS、VRAM（本行程峰值）、RAM、審查開銷
$PY $E5 $LLM bench --n 25 | tee eval/results/bench_colab.json

nvidia-smi
echo "完成。結果在 eval/results/：results.csv（彙總）、*.json（逐題）、bench_colab.json（效能）"
