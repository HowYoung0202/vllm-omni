#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Container side: run latency phases (one server per profile, all workloads in
# one pytest invocation) and isolated memory runs (one fresh server per
# memory_table workload x profile).
#
#   bash run_campaign.sh                         # latency + memory, all profiles
#   bash run_campaign.sh --profile tp1           # one profile
#   bash run_campaign.sh --profile sp2 --only t2i_2048x2048
#   bash run_campaign.sh --smoke                 # TP1, 1 workload, 1 warmup + 1 request
#   bash run_campaign.sh --skip-memory           # latency only
#   bash run_campaign.sh --profile tp1 --force   # rerun already successful work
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
CAMPAIGN_RESULTS_ROOT="${ABS_CAMPAIGN}/results"
ABS_RESULTS="${CAMPAIGN_RESULTS_ROOT}/${MACHINE}"
CFG_DIR="${ABS_RESULTS}/configs"
RUN_CFG_DIR="${CFG_DIR}/runs"
RAW_DIR="${ABS_RESULTS}/raw"
LOG_DIR="${ABS_RESULTS}/logs"
NPU_DIR="${ABS_RESULTS}/npu"
TIMING_DIR="${ABS_RESULTS}/timings"
SUMMARIES_DIR="${ABS_RESULTS}/summaries"
SMOKE_DIR="${ABS_RESULTS}/smoke"
FAILURES_FILE="${ABS_RESULTS}/failures.json"
TIMEOUT_HOOK_DIR="${SCRIPT_DIR}/lib/timeout_hook"

usage() {
  cat <<'EOF'
Usage: bash run_campaign.sh [options]
  --profile tp1|tp2|sp2|sp4[,..]   select profile(s); default all configured profiles
  --only <workload>[,<workload>]   select workload(s) by campaign.json name; repeatable
  --smoke                          run only TP1, 1 workload, 1 warmup + 1 request
  --skip-memory                    skip the isolated memory runs
  --force                          rerun workloads that already have successful summaries
  -h, --help                       show this help
EOF
}

PROFILE_ARG=""
ONLY_ARG=""
FORCE=0
SKIP_MEMORY=0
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
    --smoke)
      SMOKE=1
      shift
      ;;
    --skip-memory)
      SKIP_MEMORY=1
      shift
      ;;
    --force)
      FORCE=1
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

is_success_summary() {
  local summary_file="$1"
  local run_kind="$2"
  local profile="$3"
  local workload="$4"
  [[ -f "${summary_file}" ]] || return 1
  "${PYTHON_BIN}" -m lib.summarize --is-success "${summary_file}" \
    --campaign "${CAMPAIGN_JSON}" --profile "${profile}" --workload "${workload}" \
    --run-kind "${run_kind}" >/dev/null 2>&1
}

start_npu_sampler() {
  local out_file="$1"
  : > "${out_file}"
  (
    while true; do
      date -u +%Y-%m-%dT%H:%M:%S.%3N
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
  local resolved_devices="$2"
  local raw_dir="$3"
  local log_file="$4"
  local server_timeout="$5"
  local request_timeout="$6"
  local run_timeout="$7"
  local rc=0
  (
    cd "${REPO_DIR}" || exit 1
    PYTHONPATH="${TIMEOUT_HOOK_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
    DIFFUSION_SERVER_TIMEOUT="${server_timeout}" \
    DIFFUSION_REQUEST_TIMEOUT="${request_timeout}" \
    DIFFUSION_TIMEOUT_HOOK_DIR="${TIMEOUT_HOOK_DIR}" \
    ASCEND_RT_VISIBLE_DEVICES="${resolved_devices}" \
    DIFFUSION_BENCHMARK_DIR="${raw_dir}" \
    DIFFUSION_BENCHMARK_CWD="${REPO_DIR}/tests" \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
      timeout -k 30 "${run_timeout}" \
      "${PYTHON_BIN}" -m pytest tests/dfx/perf/scripts/run_diffusion_benchmark.py \
        --test-config-file "${config_file}" -q -s
  ) > "${log_file}" 2>&1 || rc=$?
  if [[ "${rc}" -eq 124 || "${rc}" -eq 137 ]]; then
    echo "ERROR: pytest timed out after ${run_timeout}s (outer timeout; process group killed)" >> "${log_file}"
  fi
  return "${rc}"
}

run_and_summarize() {
  local run_kind="$1"
  local profile="$2"
  local config_file="$3"
  local raw_dir="$4"
  local summaries_root="$5"
  local failures_file="$6"
  local base_dir="$7"
  local resolved_devices="$8"
  local workloads_csv="$9"
  local run_label="${10}"

  mkdir -p "${base_dir}/logs" "${base_dir}/npu" "${base_dir}/timings"
  local TS
  TS="$(date -u +%Y%m%d-%H%M%S)"
  local run_id="${run_kind}_${profile}${SUFFIX}_${run_label}_${TS}_$$_${RANDOM}"
  local run_raw_dir="${raw_dir}/${run_id}"
  mkdir -p "${run_raw_dir}"
  local run_log="${base_dir}/logs/run_${run_id}.log"
  local npu_before="${base_dir}/npu/npu_before_${run_id}.txt"
  local npu_samples="${base_dir}/npu/npu_samples_${run_id}.txt"
  local npu_after="${base_dir}/npu/npu_after_${run_id}.txt"
  local timing_file="${base_dir}/timings/omni_timing_${run_id}.txt"
  local timeout_values server_timeout request_timeout run_timeout
  timeout_values="$("${PYTHON_BIN}" -m lib.plan --mode timeouts --campaign "${CAMPAIGN_JSON}" \
    --profile "${profile}" --workloads "${workloads_csv}")" || {
    echo "ERROR: could not resolve timeout settings for ${run_kind}/${profile}" >&2
    return 1
  }
  read -r server_timeout request_timeout run_timeout <<< "${timeout_values}"
  if [[ -z "${server_timeout:-}" || -z "${request_timeout:-}" || -z "${run_timeout:-}" ]]; then
    echo "ERROR: invalid timeout settings for ${run_kind}/${profile}: ${timeout_values}" >&2
    return 1
  fi
  local git_sha
  git_sha="$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || true)"
  echo "   log=${run_log} server_timeout=${server_timeout}s request_timeout=${request_timeout}s run_timeout=${run_timeout}s"
  echo "   raw=${run_raw_dir} run_id=${run_id}"
  npu-smi info > "${npu_before}" 2>&1 || true
  start_npu_sampler "${npu_samples}"
  local rc=0
  run_pytest_config "${config_file}" "${resolved_devices}" "${run_raw_dir}" "${run_log}" \
    "${server_timeout}" "${request_timeout}" "${run_timeout}" || rc=$?
  stop_npu_sampler
  npu-smi info > "${npu_after}" 2>&1 || true
  grep -h "OmniTiming" "${run_log}" > "${timing_file}" 2>/dev/null || true
  if ! "${PYTHON_BIN}" -m lib.summarize \
    --campaign "${CAMPAIGN_JSON}" --machine "${MACHINE}" --profile "${profile}" \
    --run-kind "${run_kind}" --raw-dir "${run_raw_dir}" --config "${config_file}" \
    --summaries-dir "${summaries_root}" --devices "${resolved_devices}" \
    --npu-samples "${npu_samples}" --npu-before "${npu_before}" --npu-after "${npu_after}" \
    --log-file "${run_log}" --timing-file "${timing_file}" \
    --git-sha "${git_sha}" --run-id "${run_id}" --run-timestamp "${TS}" --exit-code "${rc}" \
    --failures-file "${failures_file}"; then
    echo "ERROR: summarize failed for ${run_kind}/${profile}" >&2
    rc=1
  fi
  local workload
  local IFS=','
  for workload in ${workloads_csv}; do
    if ! is_success_summary "${summaries_root}/${run_kind}/${profile}/${workload}.json" \
      "${run_kind}" "${profile}" "${workload}"; then
      rc=1
    fi
  done
  return "${rc}"
}

if [[ "${SMOKE}" == "1" ]]; then
  if [[ -n "${PROFILE_ARG}" && "${PROFILE_ARG}" != "tp1" ]]; then
    echo "--smoke only runs TP1 (got --profile ${PROFILE_ARG})" >&2
    exit 2
  fi
  mkdir -p "${CFG_DIR}" "${SMOKE_DIR}/raw"
  SMOKE_CFG="${CFG_DIR}/smoke${SUFFIX}.json"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/make_config.py" --campaign "${CAMPAIGN_JSON}" \
    --machine "${MACHINE}" --smoke --out "${SMOKE_CFG}" || exit 1
  RESOLVED_DEVICES="$(resolve_devices tp1)" || exit 1
  if [[ -z "${RESOLVED_DEVICES}" ]]; then
    echo "ERROR: could not resolve TP1 devices" >&2
    exit 1
  fi
  SMOKE_WORKLOADS="$("${PYTHON_BIN}" -c '
import json
import sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print(",".join(p["name"] for case in data for p in case["benchmark_params"]))
' "${SMOKE_CFG}")" || exit 1
  echo "== SMOKE tp1 devices=${RESOLVED_DEVICES} config=${SMOKE_CFG} workloads=${SMOKE_WORKLOADS}"
  if ! run_and_summarize "smoke" "tp1" "${SMOKE_CFG}" "${SMOKE_DIR}/raw" \
    "${SMOKE_DIR}/summaries" "${SMOKE_DIR}/failures.json" "${SMOKE_DIR}" \
    "${RESOLVED_DEVICES}" "${SMOKE_WORKLOADS}" "run"; then
    echo "smoke failed; see ${SMOKE_DIR}/logs/" >&2
    exit 1
  fi
  echo "smoke passed (${SMOKE_WORKLOADS})"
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

ONLY_PLAN_ARGS=()
if [[ -n "${ONLY_ARG}" ]]; then
  ONLY_PLAN_ARGS=(--only "${ONLY_ARG}")
fi
FORCE_PLAN_ARGS=()
if [[ "${FORCE}" == "1" ]]; then
  FORCE_PLAN_ARGS=(--force)
fi

FAILED=0
for profile in "${profile_list[@]}"; do
  RESOLVED_DEVICES="$(resolve_devices "${profile}")"
  if [[ $? -ne 0 || -z "${RESOLVED_DEVICES}" ]]; then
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
  PENDING_CSV="$("${PYTHON_BIN}" -m lib.plan --mode latency --campaign "${CAMPAIGN_JSON}" \
    --results-root "${CAMPAIGN_RESULTS_ROOT}" --machine "${MACHINE}" \
    --profile "${profile}" "${ONLY_PLAN_ARGS[@]}" "${FORCE_PLAN_ARGS[@]}" --format comma)" || {
    echo "ERROR: could not plan latency phase for profile ${profile}" >&2
    FAILED=$((FAILED + 1))
    continue
  }
  if [[ -z "${PENDING_CSV}" ]]; then
    echo "SKIP latency ${profile} (all selected workloads have successful summaries)"
    continue
  fi
  RUN_CFG="${RUN_CFG_DIR}/latency__${profile}${SUFFIX}.json"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/make_config.py" --campaign "${CAMPAIGN_JSON}" \
    --machine "${MACHINE}" --profile "${profile}" --only "${PENDING_CSV}" --out "${RUN_CFG}" || {
    echo "ERROR: make_config failed for latency/${profile}" >&2
    FAILED=$((FAILED + 1))
    continue
  }
  echo "== LATENCY ${profile} pending=${PENDING_CSV} devices=${RESOLVED_DEVICES} config=${RUN_CFG}"
  if ! run_and_summarize "latency" "${profile}" "${RUN_CFG}" "${RAW_DIR}" \
    "${SUMMARIES_DIR}" "${FAILURES_FILE}" "${ABS_RESULTS}" "${RESOLVED_DEVICES}" "${PENDING_CSV}" "${profile}"; then
    FAILED=$((FAILED + 1))
    echo "FAIL latency/${profile}; see ${LOG_DIR}/" >&2
  fi
done

if [[ "${SKIP_MEMORY}" != "1" ]]; then
  for profile in "${profile_list[@]}"; do
    RESOLVED_DEVICES="$(resolve_devices "${profile}")"
    if [[ $? -ne 0 || -z "${RESOLVED_DEVICES}" ]]; then
      echo "ERROR: cannot resolve devices for profile ${profile}" >&2
      FAILED=$((FAILED + 1))
      continue
    fi
    MEMORY_LIST="$("${PYTHON_BIN}" -m lib.plan --mode memory --campaign "${CAMPAIGN_JSON}" \
      --results-root "${CAMPAIGN_RESULTS_ROOT}" --machine "${MACHINE}" \
      --profile "${profile}" "${ONLY_PLAN_ARGS[@]}" "${FORCE_PLAN_ARGS[@]}")" || {
      echo "ERROR: could not plan memory runs for profile ${profile}" >&2
      FAILED=$((FAILED + 1))
      continue
    }
    while IFS= read -r memory_workload; do
      [[ -n "${memory_workload}" ]] || continue
      MEM_CFG="${RUN_CFG_DIR}/memory__${profile}__${memory_workload}${SUFFIX}.json"
      "${PYTHON_BIN}" "${SCRIPT_DIR}/make_config.py" --campaign "${CAMPAIGN_JSON}" \
        --machine "${MACHINE}" --profile "${profile}" --only "${memory_workload}" \
        --run-kind memory --out "${MEM_CFG}" || {
        echo "ERROR: make_config failed for memory/${profile}/${memory_workload}" >&2
        FAILED=$((FAILED + 1))
        continue
      }
      echo "== MEMORY ${profile}/${memory_workload} devices=${RESOLVED_DEVICES} config=${MEM_CFG}"
      if ! run_and_summarize "memory" "${profile}" "${MEM_CFG}" "${RAW_DIR}" \
        "${SUMMARIES_DIR}" "${FAILURES_FILE}" "${ABS_RESULTS}" "${RESOLVED_DEVICES}" \
        "${memory_workload}" "${profile}__${memory_workload}"; then
        FAILED=$((FAILED + 1))
        echo "FAIL memory/${profile}/${memory_workload}; see ${LOG_DIR}/" >&2
      fi
    done <<< "${MEMORY_LIST}"
  done
fi

FAIL_RC=0
FAIL_OUTPUT="$("${PYTHON_BIN}" -m lib.summarize --refresh-failures-only \
  --campaign "${CAMPAIGN_JSON}" \
  --summaries-dir "${SUMMARIES_DIR}" --failures-file "${FAILURES_FILE}" --machine "${MACHINE}" 2>&1)" || FAIL_RC=$?
echo "${FAIL_OUTPUT}"
echo "failures file: ${FAILURES_FILE}"
FAIL_REFRESH=0
if [[ "${FAIL_RC}" -ne 0 ]]; then
  echo "ERROR: failed to refresh failures.json (rc=${FAIL_RC})" >&2
  FAIL_REFRESH=1
fi
FAIL_COUNT="$(printf '%s\n' "${FAIL_OUTPUT}" | sed -n 's/^failures: \([0-9][0-9]*\)$/\1/p' | tail -n 1)"
if [[ ! "${FAIL_COUNT}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: could not parse failure count from refresh-failures output" >&2
  FAIL_REFRESH=1
  FAIL_COUNT=0
fi
if [[ "${FAILED}" -gt 0 || "${FAIL_REFRESH}" -ne 0 || "${FAIL_COUNT}" -gt 0 ]]; then
  echo "campaign finished with failures (new=${FAILED}, recorded=${FAIL_COUNT}, refresh_rc=${FAIL_RC})" >&2
  exit 1
fi
echo "campaign finished: all selected workloads succeeded"
exit 0
