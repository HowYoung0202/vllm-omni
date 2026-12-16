#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Container side: run the armed campaign workloads one workload run at a time.
#
#   bash run_campaign.sh                         # all profiles, all workloads
#   bash run_campaign.sh --profile tp1           # one profile
#   bash run_campaign.sh --profile sp2 --only t2i_2048x2048
#   bash run_campaign.sh --smoke                 # TP1, 1 workload, 1 warmup + 1 request
#   bash run_campaign.sh --profile tp1 --force   # rerun already successful workloads
#
# Env knobs: MACHINE (default a3), DEVICES (e.g. 4,5,6,7), DEVICES_<PROFILE>,
# PYTHON_BIN (default python), RUN_TAG (artifact filename suffix).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAMPAIGN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${CAMPAIGN_DIR}/../../.." && pwd)}"
CAMPAIGN_JSON="${CAMPAIGN_DIR}/campaign.json"
PYTHON_BIN="${PYTHON_BIN:-python}"
MACHINE="${MACHINE:-a3}"
CAMPAIGN_REL="tests/perf-campaigns/$(basename "${CAMPAIGN_DIR}")"
ABS_CAMPAIGN="${REPO_DIR}/${CAMPAIGN_REL}"
ABS_RESULTS="${ABS_CAMPAIGN}/results/${MACHINE}"
CFG_DIR="${ABS_RESULTS}/configs"
RUN_CFG_DIR="${CFG_DIR}/runs"
RAW_DIR="${ABS_RESULTS}/raw"
LOG_DIR="${ABS_RESULTS}/logs"
NPU_DIR="${ABS_RESULTS}/npu"
TIMING_DIR="${ABS_RESULTS}/timings"
SUMMARIES_DIR="${ABS_RESULTS}/summaries"
SMOKE_DIR="${ABS_RESULTS}/smoke"
FAILURES_FILE="${ABS_RESULTS}/failures.json"

usage() {
  cat <<'EOF'
Usage: bash run_campaign.sh [options]
  --profile tp1|tp2|sp2|sp4[,..]   select profile(s); default all configured profiles
  --only <workload>[,<workload>]   select workload(s) by campaign.json name; repeatable
  --smoke                          run only TP1, 1 workload, 1 warmup + 1 request
  --force                          rerun workloads that already have a successful summary
  -h, --help                       show this help
EOF
}

PROFILE_ARG=""
ONLY_ARG=""
FORCE=0
SMOKE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      [[ $# -ge 2 ]] || { echo "--profile requires a value" >&2; exit 2; }
      PROFILE_ARG="$2"
      shift 2
      ;;
    --profile=*)
      PROFILE_ARG="${1#*=}"
      shift
      ;;
    --only)
      [[ $# -ge 2 ]] || { echo "--only requires a value" >&2; exit 2; }
      if [[ -n "${ONLY_ARG}" ]]; then ONLY_ARG="${ONLY_ARG},$2"; else ONLY_ARG="$2"; fi
      shift 2
      ;;
    --only=*)
      value="${1#*=}"
      if [[ -n "${ONLY_ARG}" ]]; then ONLY_ARG="${ONLY_ARG},${value}"; else ONLY_ARG="${value}"; fi
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --smoke)
      SMOKE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

RUN_TAG="${RUN_TAG:-}"
if [[ -n "${RUN_TAG}" && ! "${RUN_TAG}" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "RUN_TAG may only contain letters, digits, dot, underscore and hyphen" >&2
  exit 2
fi
SUFFIX=""
if [[ -n "${RUN_TAG}" ]]; then
  SUFFIX="_${RUN_TAG}"
fi

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

SAMPLER_PID=""
cleanup() {
  if [[ -n "${SAMPLER_PID}" ]]; then
    kill "${SAMPLER_PID}" 2>/dev/null || true
    wait "${SAMPLER_PID}" 2>/dev/null || true
    SAMPLER_PID=""
  fi
}
trap cleanup EXIT

resolve_devices() {
  local profile="$1"
  "${PYTHON_BIN}" -c '
import os
import sys
from lib.campaign import load_campaign, resolve_profile_devices
campaign = load_campaign(sys.argv[1])
print(",".join(resolve_profile_devices(campaign, sys.argv[2], os.environ)))
' "${CAMPAIGN_JSON}" "${profile}"
}

resolve_workloads() {
  local only_csv="$1"
  "${PYTHON_BIN}" -c '
import sys
from lib.campaign import load_campaign
from lib.configs import select_workloads
campaign = load_campaign(sys.argv[1])
raw = sys.argv[2].strip() if len(sys.argv) > 2 else ""
only = [item.strip() for item in raw.split(",") if item.strip()] if raw else None
for workload in select_workloads(campaign, only=only):
    print(workload["name"])
' "${CAMPAIGN_JSON}" "${only_csv}"
}

is_success_summary() {
  local summary_file="$1"
  [[ -f "${summary_file}" ]] || return 1
  "${PYTHON_BIN}" -m lib.summarize --is-success "${summary_file}" >/dev/null 2>&1
}

start_npu_sampler() {
  local out_file="$1"
  : > "${out_file}"
  (
    while true; do
      date +%Y-%m-%dT%H:%M:%S.%3N
      npu-smi info 2>&1 || true
      sleep 2
    done
  ) > "${out_file}" &
  SAMPLER_PID=$!
}

stop_npu_sampler() {
  if [[ -n "${SAMPLER_PID}" ]]; then
    kill "${SAMPLER_PID}" 2>/dev/null || true
    wait "${SAMPLER_PID}" 2>/dev/null || true
    SAMPLER_PID=""
  fi
}

run_pytest_config() {
  local config_file="$1"
  local devices="$2"
  local raw_dir="$3"
  local log_file="$4"
  local rc=0
  (
    cd "${REPO_DIR}" || exit 1
    ASCEND_RT_VISIBLE_DEVICES="${devices}" \
    DIFFUSION_BENCHMARK_DIR="${raw_dir}" \
    DIFFUSION_BENCHMARK_CWD="${REPO_DIR}/tests" \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
      "${PYTHON_BIN}" -m pytest tests/dfx/perf/scripts/run_diffusion_benchmark.py \
        --test-config-file "${config_file}" -q -s
  ) > "${log_file}" 2>&1 || rc=$?
  return "${rc}"
}

if [[ "${SMOKE}" == "1" ]]; then
  if [[ -n "${PROFILE_ARG}" && "${PROFILE_ARG}" != "tp1" ]]; then
    echo "--smoke only runs TP1 (got --profile ${PROFILE_ARG})" >&2
    exit 2
  fi
  mkdir -p "${CFG_DIR}" "${SMOKE_DIR}/raw" "${SMOKE_DIR}/logs" "${SMOKE_DIR}/npu" \
    "${SMOKE_DIR}/timings" "${SMOKE_DIR}/summaries"
  SMOKE_CFG="${CFG_DIR}/smoke${SUFFIX}.json"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/make_config.py" --campaign "${CAMPAIGN_JSON}" \
    --machine "${MACHINE}" --smoke --out "${SMOKE_CFG}" || exit 1
  DEVICES="$(resolve_devices tp1)" || exit 1
  if [[ -z "${DEVICES}" ]]; then
    echo "ERROR: could not resolve TP1 devices" >&2
    exit 1
  fi
  TS="$(date +%Y%m%d-%H%M%S)"
  RUN_ID="smoke${SUFFIX}_${TS}"
  RUN_LOG="${SMOKE_DIR}/logs/run_${RUN_ID}.log"
  NPU_BEFORE="${SMOKE_DIR}/npu/npu_before_${RUN_ID}.txt"
  NPU_SAMPLES="${SMOKE_DIR}/npu/npu_samples_${RUN_ID}.txt"
  NPU_AFTER="${SMOKE_DIR}/npu/npu_after_${RUN_ID}.txt"
  TIMING_FILE="${SMOKE_DIR}/timings/omni_timing_${RUN_ID}.txt"
  GIT_SHA="$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || true)"
  echo "== SMOKE tp1 devices=${DEVICES} config=${SMOKE_CFG}"
  npu-smi info > "${NPU_BEFORE}" 2>&1 || true
  start_npu_sampler "${NPU_SAMPLES}"
  RC=0
  run_pytest_config "${SMOKE_CFG}" "${DEVICES}" "${SMOKE_DIR}/raw" "${RUN_LOG}" || RC=$?
  stop_npu_sampler
  npu-smi info > "${NPU_AFTER}" 2>&1 || true
  grep -h "OmniTiming" "${RUN_LOG}" > "${TIMING_FILE}" 2>/dev/null || true
  "${PYTHON_BIN}" -m lib.summarize \
    --campaign "${CAMPAIGN_JSON}" --machine "${MACHINE}" --profile tp1 \
    --raw-dir "${SMOKE_DIR}/raw" --config "${SMOKE_CFG}" \
    --summaries-dir "${SMOKE_DIR}/summaries" --devices "${DEVICES}" \
    --npu-samples "${NPU_SAMPLES}" --npu-before "${NPU_BEFORE}" --npu-after "${NPU_AFTER}" \
    --log-file "${RUN_LOG}" --timing-file "${TIMING_FILE}" \
    --git-sha "${GIT_SHA}" --run-timestamp "${TS}" --exit-code "${RC}" \
    --failures-file "${SMOKE_DIR}/failures.json" || true
  SMOKE_OK=1
  if [[ "${RC}" -ne 0 ]]; then
    SMOKE_OK=0
  fi
  SMOKE_COUNT=0
  for summary_file in "${SMOKE_DIR}/summaries/tp1/"*.json; do
    [[ -e "${summary_file}" ]] || continue
    SMOKE_COUNT=$((SMOKE_COUNT + 1))
    if ! is_success_summary "${summary_file}"; then
      SMOKE_OK=0
    fi
  done
  if [[ "${SMOKE_COUNT}" -eq 0 ]]; then
    SMOKE_OK=0
  fi
  if [[ "${SMOKE_OK}" != "1" ]]; then
    echo "smoke failed (rc=${RC}); log tail: ${RUN_LOG}" >&2
    tail -n 80 "${RUN_LOG}" || true
    exit 1
  fi
  echo "smoke passed (${SMOKE_COUNT} workload(s)); log=${RUN_LOG}"
  exit 0
fi

if [[ -z "${PROFILE_ARG}" || "${PROFILE_ARG}" == "all" ]]; then
  profile_list=(tp1 tp2 sp2 sp4)
else
  IFS=',' read -r -a profile_list <<< "${PROFILE_ARG}"
fi
for profile in "${profile_list[@]}"; do
  case "${profile}" in
    tp1|tp2|sp2|sp4) ;;
    *)
      echo "invalid profile '${profile}'; expected tp1, tp2, sp2 or sp4" >&2
      exit 2
      ;;
  esac
done

mkdir -p "${CFG_DIR}" "${RUN_CFG_DIR}" "${RAW_DIR}" "${LOG_DIR}" "${NPU_DIR}" \
  "${TIMING_DIR}" "${SUMMARIES_DIR}"

GIT_SHA="$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || true)"
FAILED=0

for profile in "${profile_list[@]}"; do
  DEVICES="$(resolve_devices "${profile}")"
  if [[ $? -ne 0 || -z "${DEVICES}" ]]; then
    echo "ERROR: cannot resolve devices for profile ${profile}" >&2
    FAILED=$((FAILED + 1))
    continue
  fi
  FULL_CFG="${CFG_DIR}/${profile}${SUFFIX}.json"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/make_config.py" --campaign "${CAMPAIGN_JSON}" \
    --machine "${MACHINE}" --profile "${profile}" --out "${FULL_CFG}" || {
    echo "ERROR: make_config failed for profile ${profile}" >&2
    FAILED=$((FAILED + 1))
    continue
  }
  WORKLOADS_LIST="$(resolve_workloads "${ONLY_ARG}")"
  if [[ $? -ne 0 ]]; then
    echo "ERROR: could not resolve workload selection for profile ${profile}" >&2
    FAILED=$((FAILED + 1))
    continue
  fi
  while IFS= read -r workload; do
    [[ -n "${workload}" ]] || continue
    SUMMARY_FILE="${SUMMARIES_DIR}/${profile}/${workload}.json"
    if [[ "${FORCE}" != "1" ]] && is_success_summary "${SUMMARY_FILE}"; then
      echo "SKIP ${profile}/${workload} (successful summary already exists)"
      continue
    fi
    RUN_CFG="${RUN_CFG_DIR}/${profile}__${workload}${SUFFIX}.json"
    "${PYTHON_BIN}" "${SCRIPT_DIR}/make_config.py" --campaign "${CAMPAIGN_JSON}" \
      --machine "${MACHINE}" --profile "${profile}" --only "${workload}" --out "${RUN_CFG}" || {
      echo "ERROR: make_config failed for ${profile}/${workload}" >&2
      FAILED=$((FAILED + 1))
      continue
    }
    TS="$(date +%Y%m%d-%H%M%S)"
    RUN_ID="${profile}${SUFFIX}_${workload}_${TS}"
    RUN_LOG="${LOG_DIR}/run_${RUN_ID}.log"
    NPU_BEFORE="${NPU_DIR}/npu_before_${RUN_ID}.txt"
    NPU_SAMPLES="${NPU_DIR}/npu_samples_${RUN_ID}.txt"
    NPU_AFTER="${NPU_DIR}/npu_after_${RUN_ID}.txt"
    TIMING_FILE="${TIMING_DIR}/omni_timing_${RUN_ID}.txt"
    echo "== RUN ${profile}/${workload} devices=${DEVICES} config=${RUN_CFG}"
    npu-smi info > "${NPU_BEFORE}" 2>&1 || true
    start_npu_sampler "${NPU_SAMPLES}"
    RC=0
    run_pytest_config "${RUN_CFG}" "${DEVICES}" "${RAW_DIR}" "${RUN_LOG}" || RC=$?
    stop_npu_sampler
    npu-smi info > "${NPU_AFTER}" 2>&1 || true
    grep -h "OmniTiming" "${RUN_LOG}" > "${TIMING_FILE}" 2>/dev/null || true
    "${PYTHON_BIN}" -m lib.summarize \
      --campaign "${CAMPAIGN_JSON}" --machine "${MACHINE}" --profile "${profile}" \
      --raw-dir "${RAW_DIR}" --config "${RUN_CFG}" \
      --summaries-dir "${SUMMARIES_DIR}" --devices "${DEVICES}" \
      --npu-samples "${NPU_SAMPLES}" --npu-before "${NPU_BEFORE}" --npu-after "${NPU_AFTER}" \
      --log-file "${RUN_LOG}" --timing-file "${TIMING_FILE}" \
      --git-sha "${GIT_SHA}" --run-timestamp "${TS}" --exit-code "${RC}" \
      --failures-file "${FAILURES_FILE}" || true
    if [[ "${RC}" -ne 0 ]]; then
      FAILED=$((FAILED + 1))
      echo "FAIL ${profile}/${workload} rc=${RC}; see ${RUN_LOG}" >&2
    fi
  done <<< "${WORKLOADS_LIST}"
done

"${PYTHON_BIN}" -m lib.summarize --refresh-failures-only \
  --summaries-dir "${SUMMARIES_DIR}" --failures-file "${FAILURES_FILE}" --machine "${MACHINE}" || true
echo "failures file: ${FAILURES_FILE}"
if [[ "${FAILED}" -gt 0 ]]; then
  echo "campaign finished with ${FAILED} failed run(s)" >&2
  exit 1
fi
echo "campaign finished: all selected workloads succeeded"
exit 0
