#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Container side: verify runtime vLLM-Omni v0.34.0 is importable from outside
# the checkout, install editable only when it is not importable, install runner
# dependencies and export the required runtime environment variables.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAMPAIGN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${CAMPAIGN_DIR}/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MACHINE="${MACHINE:-a3}"
RESULTS_DIR="$("${PYTHON_BIN}" -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("results_dir", "results"))' "${CAMPAIGN_DIR}/campaign.json" 2>/dev/null || echo results)"
SETUP_STATE_FILE="${SETUP_STATE_FILE:-${CAMPAIGN_DIR}/${RESULTS_DIR}/${MACHINE}/setup_env.json}"
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

echo "== 1/4 NPU visibility =="
if command -v npu-smi >/dev/null 2>&1; then
  npu-smi info | head -25 || true
else
  echo "npu-smi not available on PATH"
fi

echo "== 2/4 vLLM-Omni import/version check (cwd outside checkout) =="
CHECK_RC=0
CHECK_OUTPUT="$("${PYTHON_BIN}" -m lib.setup_env check \
  --python-bin "${PYTHON_BIN}" \
  --probe-cwd "${SETUP_PROBE_CWD:-/tmp}" \
  --state-file "${SETUP_STATE_FILE}" 2>&1)" || CHECK_RC=$?
echo "${CHECK_OUTPUT}"
case "${CHECK_RC}" in
  0)
    echo "Runtime vLLM-Omni v0.34.0 is already importable; skipping editable install"
    ;;
  10)
    echo "Runtime vLLM-Omni is not importable; installing editable from ${REPO_DIR} with the NPU target"
    (
      cd "${REPO_DIR}" || exit 1
      VLLM_OMNI_TARGET_DEVICE=npu "${PYTHON_BIN}" -m pip install -v -e . --no-build-isolation \
        --extra-index-url https://ascend.devcloud.huaweicloud.com/cann/pypi/simple
    )
    "${PYTHON_BIN}" -m lib.setup_env state --state-file "${SETUP_STATE_FILE}" --installed true
    echo "Post-install runtime probe:"
    "${PYTHON_BIN}" -m lib.setup_env probe \
      --python-bin "${PYTHON_BIN}" --probe-cwd "${SETUP_PROBE_CWD:-/tmp}"
    ;;
  *)
    echo "ERROR: runtime vLLM-Omni check failed; refusing to install" >&2
    exit 1
    ;;
esac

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
