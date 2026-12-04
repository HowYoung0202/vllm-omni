#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Container side: install vLLM-Omni v0.34.0 in editable mode plus the
# benchmark-client dependencies, then verify the NPU is visible.
#
#   cd /data/vllm-omni && bash "tests/qwen2.1 temp/scripts/setup_env.sh"
set -euo pipefail

REPO_DIR="${REPO_DIR:-/data/vllm-omni}"
cd "${REPO_DIR}"

echo "== 1/3 NPU visibility =="
npu-smi info | head -25

echo
echo "== 2/3 vLLM-Omni source pin =="
git rev-parse HEAD
TAG="$(git describe --tags --exact-match HEAD 2>/dev/null || true)"
if [[ "${TAG}" != "v0.34.0" ]]; then
  echo "WARNING: HEAD tag is '${TAG:-untagged}', campaign targets v0.34.0."
  echo "         checkout the tag or record the deviation in environment.json."
fi

echo
echo "== 3/3 Install =="
VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e . --no-build-isolation \
  --extra-index-url https://ascend.devcloud.huaweicloud.com/cann/pypi/simple
# Runner needs psutil; the custom JSONL dataset needs pandas; assets are PNG.
# pytest addopts use --dist=loadgroup (pytest-xdist) and tests fixtures import
# pytest_asyncio; yaml/numpy/aiohttp/tqdm/requests are used by the runner/client.
pip install psutil pandas pillow pyyaml numpy aiohttp tqdm requests \
  pytest pytest-xdist pytest-asyncio

cat >> /root/.bashrc <<'EOF'
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
EOF
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

python - <<'EOF'
import torch, torch_npu, vllm_omni
print("torch", torch.__version__, "| torch_npu", torch_npu.__version__)
print("npu available:", torch.npu.is_available())
EOF

echo
echo "Setup complete. Next: bash 'tests/qwen2.1 temp/scripts/collect_env.sh'"
