#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Container side: verify vLLM-Omni v0.34.0 is importable, install it from the
# checkout with the NPU target when needed, install runner dependencies and
# export the required runtime environment variables.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "${REPO_DIR}"

echo "== 1/4 NPU visibility =="
if command -v npu-smi >/dev/null 2>&1; then
  npu-smi info | head -25 || true
else
  echo "npu-smi not available on PATH"
fi

echo "== 2/4 vLLM-Omni import/version check =="
if "${PYTHON_BIN}" -c 'import vllm_omni, sys; v = getattr(vllm_omni, "__version__", ""); print("vllm_omni", v); sys.exit(0 if v in ("0.34.0", "v0.34.0") else 1)'; then
  echo "vLLM-Omni v0.34.0 is already importable"
else
  echo "vLLM-Omni is missing or not v0.34.0; installing editable from ${REPO_DIR} with the NPU target"
  VLLM_OMNI_TARGET_DEVICE=npu "${PYTHON_BIN}" -m pip install -v -e . --no-build-isolation \
    --extra-index-url https://ascend.devcloud.huaweicloud.com/cann/pypi/simple
  "${PYTHON_BIN}" -c 'import vllm_omni; print("vllm_omni", getattr(vllm_omni, "__version__", ""))'
fi

echo "== 3/4 runner dependencies =="
if ! "${PYTHON_BIN}" -c 'import aiohttp, numpy, pandas, PIL, psutil, pytest, pytest_asyncio, requests, tqdm, xdist, yaml' >/dev/null 2>&1; then
  "${PYTHON_BIN}" -m pip install \
    psutil pandas pillow pyyaml numpy aiohttp tqdm requests \
    pytest pytest-xdist pytest-asyncio
fi

echo "== 4/4 environment =="
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
BASHRC="${HOME:-/root}/.bashrc"
if [[ -w "${BASHRC}" ]] || [[ -w "$(dirname "${BASHRC}")" ]]; then
  touch "${BASHRC}"
  grep -Fq 'VLLM_WORKER_MULTIPROC_METHOD=spawn' "${BASHRC}" || echo 'export VLLM_WORKER_MULTIPROC_METHOD=spawn' >> "${BASHRC}"
  grep -Fq 'PYTORCH_NPU_ALLOC_CONF=expandable_segments:True' "${BASHRC}" || echo 'export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True' >> "${BASHRC}"
fi
echo "Setup complete. Next: bash \"${SCRIPT_DIR}/collect_env.sh\""
