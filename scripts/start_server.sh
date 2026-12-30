#!/bin/bash
# MAGI2-A2-BRINGUP stage 1: official ascend_910b serve on 8x A2 (inside container, run in tmux)
source /work/venv/bin/activate
export PATH=/work/bin:$PATH

NIC=$(awk '$2=="00000000"{print $1; exit}' /proc/net/route)
NIC=${NIC:-enp67s0f5}
export HCCL_SOCKET_IFNAME="$NIC" GLOO_SOCKET_IFNAME="$NIC"
export VLLM_TARGET_DEVICE=npu
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200
export VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=7200
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HOME=/work/home
export HF_HOME=/work/hf_cache
export XDG_CACHE_HOME=/work/xdg_cache
export TMPDIR=/tmp

echo "=== server env ==="
echo "NIC=$NIC HCCL_SOCKET_IFNAME=$HCCL_SOCKET_IFNAME"
python -V; pip show vllm vllm-omni 2>/dev/null | grep -E "^(Name|Version)"
date -u +"server_start_utc=%FT%TZ" | tee /work/results/server_start.txt

# NOTE: run via venv interpreter so both venv (vllm-omni + deps) and system
# (vllm 0.36.0, torch, torch_npu, vllm_ascend) are importable in one process.
exec python -m vllm.entrypoints.cli.main serve /model \
  --omni \
  --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 \
  --port 8000 \
  --num-gpus 8 \
  --tensor-parallel-size 1 \
  --ulysses-degree 8 \
  --ulysses-a2a-backend auto \
  --text-encoder-tp-size 8 \
  --vae-patch-parallel-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --dtype bfloat16 \
  --enforce-eager \
  --max-num-seqs 1 \
  --ring-degree 1 \
  --enable-distributed-layerwise-offload \
  --dlo-no-use-allgather \
  --dlo-resident-layers 0 \
  --custom-pipeline-args '{"magi2_moe_chunk_rows":16384}' \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}' \
  --init-timeout 7200 \
  --stage-init-timeout 7200 \
  2>&1 | tee /work/logs/server.log
