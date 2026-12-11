#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Container side: run one benchmark matrix (one parallelism) for both models
# and both tasks, then optionally the step-execution throughput sweep.
#
#   cd /data/vllm-omni
#   bash "tests/qwen2.1 temp/scripts/run_campaign.sh"                       # TP1, card 0
#   PARALLELISM=sp4 DEVICES=0,1,2,3 bash .../run_campaign.sh                # Ulysses SP4
#   PARALLELISM=sp2 DEVICES=2,3 MODELS=turbo TASKS=t2i bash .../run_campaign.sh
#   RUN_CONCURRENCY=1 bash .../run_campaign.sh                              # + throughput sweep
#
# Knobs:
#   MACHINE=a3                 result tree label (default: container hostname)
#   PARALLELISM=tp1|tp2|sp<N>  default tp1
#   DEVICES=0,1,...            default: tp1 -> 0, sp<N> -> 0..N-1
#   MODELS=base,turbo|base|turbo
#   TASKS=t2i,edit|t2i|edit
#   BASE_MODEL / TURBO_MODEL   checkpoint paths
#   RUN_CONCURRENCY=1          also run the TP1 step-execution sweep
#   RUN_TAG=base|turbo         suffix config/log names so two models can run in parallel
#   EXTREME=1                   only run the 2048x2048 t2i probe
#   CONC_DEVICES=0             NPU used by the sweep
set -uo pipefail

REPO_DIR="${REPO_DIR:-/data/vllm-omni}"
MACHINE="${MACHINE:-$(hostname | tr 'A-Z' 'a-z')}"
PARALLELISM="${PARALLELISM:-tp1}"
MODELS="${MODELS:-base,turbo}"
TASKS="${TASKS:-t2i,edit}"
BASE_MODEL="${BASE_MODEL:-/data/models/Qwen-Image-2.1}"
TURBO_MODEL="${TURBO_MODEL:-/data/models/Qwen-Image-2.1-Turbo}"
RUN_CONCURRENCY="${RUN_CONCURRENCY:-0}"
RUN_TAG="${RUN_TAG:-}"            # optional suffix, e.g. base/turbo, to isolate parallel runs
EXTREME="${EXTREME:-0}"          # 1 = only the 2048x2048 t2i probe
CONC_DEVICES="${CONC_DEVICES:-0}"

case "${PARALLELISM}" in
  tp1) DEFAULT_CARDS=1 ;;
  tp2) DEFAULT_CARDS=2 ;;
  sp*) DEFAULT_CARDS="${PARALLELISM#sp}" ;;
  *) echo "PARALLELISM must be tp1, tp2 or sp<N>" >&2; exit 1 ;;
esac
if [[ -z "${DEVICES:-}" ]]; then
  DEVICES="$(seq -s, 0 $((DEFAULT_CARDS - 1)))"
fi

cd "${REPO_DIR}"
CAMPAIGN="tests/qwen2.1 temp"
CFG_DIR="${CAMPAIGN}/results/${MACHINE}/configs"
RAW_DIR="${CAMPAIGN}/results/${MACHINE}/raw"
LOG_DIR="${CAMPAIGN}/results/${MACHINE}/logs"
mkdir -p "${CFG_DIR}" "${RAW_DIR}" "${LOG_DIR}"

export DIFFUSION_BENCHMARK_DIR="${REPO_DIR}/${RAW_DIR}"
export DIFFUSION_BENCHMARK_CWD="${REPO_DIR}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

SUFFIX=""
[ -n "${RUN_TAG}" ] && SUFFIX="_${RUN_TAG}"
[ "${EXTREME}" == "1" ] && SUFFIX="${SUFFIX}_extreme"
CONFIG="${CFG_DIR}/${PARALLELISM}${SUFFIX}.json"
MAKE_ARGS=(--parallelism "${PARALLELISM}" --devices "${DEVICES}"
  --models "${MODELS}" --tasks "${TASKS}"
  --base-model "${BASE_MODEL}" --turbo-model "${TURBO_MODEL}"
  --out "${CONFIG}")
[ "${EXTREME}" == "1" ] && MAKE_ARGS+=(--extreme)
python "${CAMPAIGN}/scripts/make_config.py" "${MAKE_ARGS[@]}"

run_matrix() {
  local tag="$1" cfg="$2" devices="$3"
  local log="${LOG_DIR}/phase_${tag}${SUFFIX}_$(date +%Y%m%d-%H%M%S).log"
  echo "== phase ${tag}: devices=${devices} config=${cfg}"
  echo "   log: ${log}"
  ASCEND_RT_VISIBLE_DEVICES="${devices}" \
    python -m pytest tests/dfx/perf/scripts/run_diffusion_benchmark.py \
      --test-config-file "${cfg}" -q -s 2>&1 | tee "${log}"
  local rc=${PIPESTATUS[0]}
  grep -h "OmniTiming" "${log}" > "${log%.log}_omni_timing.txt" || true
  npu-smi info > "${CAMPAIGN}/results/${MACHINE}/npu_smi_after_${tag}${SUFFIX}.txt" 2>&1 || true
  return "${rc}"
}

if [[ "${ONLY_CONCURRENCY:-0}" == "1" ]]; then
  CONC_CONFIG="${CFG_DIR}/concurrency${SUFFIX}.json"
  python "${CAMPAIGN}/scripts/make_config.py" --parallelism tp1 --devices "${CONC_DEVICES}" --models "${MODELS}" --machine "${MACHINE}" --concurrency --out "${CONC_CONFIG}"
  RC=0
  run_matrix concurrency "${CONC_CONFIG}" "${CONC_DEVICES}" || RC=$?
  exit "${RC}"
fi

RC=0
run_matrix "${PARALLELISM}" "${CONFIG}" "${DEVICES}" || RC=$?

if [[ "${RUN_CONCURRENCY}" == "1" ]]; then
  CONC_CONFIG="${CFG_DIR}/concurrency${SUFFIX}.json"
  python "${CAMPAIGN}/scripts/make_config.py" \
    --parallelism tp1 --devices "${CONC_DEVICES}" --models "${MODELS}" \
    --concurrency --out "${CONC_CONFIG}"
  run_matrix concurrency "${CONC_CONFIG}" "${CONC_DEVICES}" || RC=$?
fi

cat <<EOF

Done. Raw results: ${RAW_DIR}/diffusion_result_*.json
Logs (incl. OmniTiming engine timings): ${LOG_DIR}/

Fill the report (per machine, then once more for the combined view):
  python "${CAMPAIGN}/scripts/fill_report.py" --machines ${MACHINE}
  # after syncing both machines' results back to one tree:
  python "${CAMPAIGN}/scripts/fill_report.py" --machines a3
EOF

exit "${RC}"
