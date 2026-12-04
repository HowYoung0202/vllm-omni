#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Queue the whole campaign: for each model (base, then turbo) run every
# requested parallelism phase in order, then fill the report.
#
#   bash "tests/qwen2.1 temp/scripts/run_all_phases.sh"
#   MODELS=base PHASES=tp1,sp4 RUN_REPORT=0 bash ...
#
# Knobs:
#   MODELS=base,turbo        model order; each model runs all PHASES first
#   PHASES=tp1,sp4           parallelism order; add sp2,sp8 as needed
#   DEVICES_TP1=0            device ids per phase (must match the degree)
#   DEVICES_SP2=0,1
#   DEVICES_SP4=0,1,2,3
#   DEVICES_SP8=0,1,2,3,4,5,6,7
#   RUN_CONCURRENCY=0        set 1 to append a sweep after each model
#   CONC_DEVICES=0
#   RUN_REPORT=1             run fill_report.py at the end
#   STOP_ON_FAILURE=0        set 1 to abort the queue on the first failure
set -uo pipefail

REPO_DIR="${REPO_DIR:-/data/vllm-omni}"
MACHINE="${MACHINE:-$(hostname | tr 'A-Z' 'a-z')}"
CAMPAIGN="tests/qwen2.1 temp"
MODELS="${MODELS:-base,turbo}"
PHASES="${PHASES:-tp1,sp4}"
RUN_CONCURRENCY="${RUN_CONCURRENCY:-0}"
CONC_DEVICES="${CONC_DEVICES:-0}"
RUN_REPORT="${RUN_REPORT:-1}"
STOP_ON_FAILURE="${STOP_ON_FAILURE:-0}"

cd "${REPO_DIR}" || exit 1
LOG_DIR="${CAMPAIGN}/results/${MACHINE}/logs"
mkdir -p "${LOG_DIR}"
ORCH_LOG="${LOG_DIR}/orchestrator_$(date +%Y%m%d-%H%M%S).log"

log() { echo "[$(date +%Y-%m-%d\ %H:%M:%S)] $*" | tee -a "${ORCH_LOG}"; }

devices_for() {
  case "$1" in
    tp1) echo "${DEVICES_TP1:-0}" ;;
    sp2) echo "${DEVICES_SP2:-0,1}" ;;
    sp4) echo "${DEVICES_SP4:-0,1,2,3}" ;;
    sp8) echo "${DEVICES_SP8:-0,1,2,3,4,5,6,7}" ;;
    *)   echo "" ;;
  esac
}

run_phase() {  # model phase devices only_concurrency
  local model="$1" phase="$2" devices="$3" only_conc="${4:-0}"
  local label="${model}/${phase}"
  local run_conc=0
  [[ "${only_conc}" == "1" ]] && label="${model}/concurrency"
  [[ "${only_conc}" == "1" ]] && run_conc=1
  log "START ${label} devices=${devices}"
  MODELS="${model}" PARALLELISM="${phase}" DEVICES="${devices}" \
    MACHINE="${MACHINE}" RUN_CONCURRENCY="${run_conc}" \
    CONC_DEVICES="${CONC_DEVICES}" ONLY_CONCURRENCY="${only_conc}" \
    bash "${CAMPAIGN}/scripts/run_campaign.sh" 2>&1 | tee -a "${ORCH_LOG}"
  local rc=${PIPESTATUS[0]}
  if [[ "${rc}" -ne 0 ]]; then
    log "FAIL  ${label} rc=${rc}"
    FAILED=$((FAILED + 1))
    [[ "${STOP_ON_FAILURE}" == "1" ]] && return 2
  else
    log "OK    ${label}"
  fi
  return 0
}

FAILED=0
log "queue start: models=${MODELS} phases=${PHASES} machine=${MACHINE}"

IFS=',' read -r -a model_list <<< "${MODELS}"
IFS=',' read -r -a phase_list <<< "${PHASES}"

for model in "${model_list[@]}"; do
  for phase in "${phase_list[@]}"; do
    dev="$(devices_for "${phase}")"
    if [[ -z "${dev}" ]]; then
      log "SKIP  unknown phase ${phase}"
      continue
    fi
    run_phase "${model}" "${phase}" "${dev}" 0
    if [[ $? -eq 2 ]]; then
      log "abort on failure (STOP_ON_FAILURE=1)"
      exit 1
    fi
  done
  if [[ "${RUN_CONCURRENCY}" == "1" ]]; then
    run_phase "${model}" tp1 "${CONC_DEVICES}" 1
    if [[ $? -eq 2 ]]; then
      log "abort on failure (STOP_ON_FAILURE=1)"
      exit 1
    fi
  fi
done

if [[ "${RUN_REPORT}" == "1" ]]; then
  log "fill_report --machines ${MACHINE}"
  python "${CAMPAIGN}/scripts/fill_report.py" --machines "${MACHINE}" | tee -a "${ORCH_LOG}"
fi

log "queue done: failed=${FAILED} log=${ORCH_LOG}"
[[ "${FAILED}" -eq 0 ]]
