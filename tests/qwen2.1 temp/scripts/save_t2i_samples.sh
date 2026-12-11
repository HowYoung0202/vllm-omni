#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Save a few text-to-image samples from t2i.jsonl (sanity check only).
#
#   MODEL="$BASE_MODEL" bash "tests/qwen2.1 temp/scripts/save_t2i_samples.sh"
#   MODEL="$TURBO_MODEL" STEPS=8 TAG=turbo NUM=4 bash ...
#
# Knobs:
#   MODEL      checkpoint path (required)
#   STEPS      inference steps (default 20; use 8 for Turbo)
#   NUM        number of prompts to render (default 4)
#   WIDTH/HEIGHT default 1024x1024
#   DEVICE     visible NPU (default 0)
#   PORT       serving port (default 18091)
#   TAG        output subdirectory name (default t2i_samples)
set -uo pipefail

REPO_DIR="${REPO_DIR:-/data/vllm-omni}"
MODEL="${MODEL:-${BASE_MODEL:-}}"
STEPS="${STEPS:-20}"
NUM="${NUM:-4}"
WIDTH="${WIDTH:-1024}"
HEIGHT="${HEIGHT:-1024}"
DEVICE="${DEVICE:-0}"
PORT="${PORT:-18091}"
TAG="${TAG:-t2i_samples}"

if [[ -z "${MODEL}" ]]; then
  echo "MODEL (or BASE_MODEL) is required" >&2
  exit 1
fi

cd "${REPO_DIR}" || exit 1
OUT_DIR="${REPO_DIR}/tests/qwen2.1 temp/results/samples/${TAG}"
DATASET="${REPO_DIR}/examples/Qwen-Image-2.1/prompts/t2i.jsonl"

export ASCEND_RT_VISIBLE_DEVICES="${DEVICE}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

python -m vllm_omni.entrypoints.cli.main serve "${MODEL}" \
  --omni --host 127.0.0.1 --port "${PORT}" \
  --num-gpus 1 --enforce-eager --trust-remote-code &
SERVER_PID=$!

cleanup() {
  kill "${SERVER_PID}" 2>/dev/null || true
  sleep 3
  pkill -P "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for server on 127.0.0.1:${PORT} ..."
for _ in $(seq 1 600); do
  if python - "$PORT" <<'EOF'
import socket, sys
s = socket.socket()
s.settimeout(1)
sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
EOF
  then
    break
  fi
  sleep 2
done

python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --host 127.0.0.1 --port "${PORT}" --model "${MODEL}" \
  --endpoint /v1/images/generations --task t2i \
  --dataset custom --dataset-path "${DATASET}" \
  --num-prompts "${NUM}" --max-concurrency 1 --warmup-requests 0 \
  --width "${WIDTH}" --height "${HEIGHT}" \
  --num-inference-steps "${STEPS}" --seed 42 \
  --save-dir "${OUT_DIR}"

echo "Samples written to ${OUT_DIR}"
ls -lh "${OUT_DIR}" | head
