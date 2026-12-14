#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Run the remaining evidence collection tasks sequentially (overnight).
#
#   bash "tests/qwen2.1 temp/scripts/collect_remaining_evidence.sh"
#   FORCE=1 ...        re-run tasks even if their evidence exists
#   DEVICES=0,1,2,3 ... card set (default 4,5,6,7)
#   PROFILES=tp1 ...  profiles passed to collect_evidence.sh (default all)
#   MAX_WAIT=3600 ...  wait up to N seconds for the cards to become free
#   REPORT=0 ...       skip fill_report.py at the end
#   PACK=1 ...         also tar the evidence directory
#
# Tasks (in order):
#   turbo 1024 t2i, turbo 2048 t2i, turbo 4-image edit,
#   base 4-image edit, base 512 t2i, base 1536 t2i
set -uo pipefail

REPO_DIR=${REPO_DIR:-/data/vllm-omni}
CAMPAIGN="$REPO_DIR/tests/qwen2.1 temp"
EVID="$CAMPAIGN/evidence"
COLLECT="$CAMPAIGN/scripts/collect_evidence.sh"
LOG_DIR=${LOG_DIR:-/root/evidence_runs}
FORCE=${FORCE:-0}
MAX_WAIT=${MAX_WAIT:-1800}
REPORT=${REPORT:-1}
PACK=${PACK:-0}
TASKS=${TASKS:-all}
RETRIES=${RETRIES:-1}
DEVICES=${DEVICES:-4,5,6,7}
PROFILES=${PROFILES:-all}
FREE_LIMIT_MB=${FREE_LIMIT_MB:-6000}

# Derive per-profile card sets from DEVICES unless explicitly overridden.
IFS=',' read -r -a _devs <<< "$DEVICES"
DEVICES_TP1=${DEVICES_TP1:-${_devs[0]:-4}}
DEVICES_TP2=${DEVICES_TP2:-${_devs[0]:-4},${_devs[1]:-5}}
DEVICES_SP2=${DEVICES_SP2:-${_devs[0]:-4},${_devs[1]:-5}}
DEVICES_SP4=${DEVICES_SP4:-$DEVICES}
export DEVICES_TP1 DEVICES_TP2 DEVICES_SP2 DEVICES_SP4

mkdir -p "$LOG_DIR" "$EVID"

cleanup_env() {
  pkill -f "vllm_omni.entrypoints.cli.main serve" 2>/dev/null || true
  pkill -f "collect_evidence.sh" 2>/dev/null || true
  pkill -f "npu-smi info" 2>/dev/null || true
  rm -f /dev/shm/loky-* 2>/dev/null || true
  sleep 5
}

devices_free() {
  python - "$DEVICES" "$FREE_LIMIT_MB" <<'PY'
import re, subprocess, sys
devices = {int(d) for d in sys.argv[1].split(",")}
limit = int(sys.argv[2])
out = subprocess.check_output(["npu-smi", "info"], text=True, errors="replace")
row = re.compile(r"^\|\s*\d+\s+(\d+)\s*\|[^|]*\|\s*([^|]+)\|")
used = {}
for line in out.splitlines():
    m = row.match(line)
    if not m:
        continue
    pairs = re.findall(r"(\d+)\s*/\s*(\d+)", m.group(2))
    if len(pairs) < 2:
        continue
    used[int(m.group(1))] = int(pairs[-1][0])
busy = {d: used.get(d) for d in devices if used.get(d) is None or used[d] > limit}
if busy:
    print("busy:", busy)
    sys.exit(1)
print("free:", {d: used.get(d) for d in devices})
PY
}

wait_free() {
  local waited=0
  while ! devices_free; do
    if (( waited >= MAX_WAIT )); then
      echo "cards still busy after ${MAX_WAIT}s; skip"
      return 1
    fi
    echo "waiting for cards ${DEVICES} to be free (${waited}s)…"
    sleep 60
    waited=$((waited + 60))
  done
}

task_done() {
  local suffix=$1 profile
  for profile in tp1 tp2 sp2 sp4; do
    local f="$EVID/per_request_${profile}${suffix}.jsonl"
    if [[ ! -s "$f" ]]; then
      return 1
    fi
    local lines
    lines=$(wc -l < "$f")
    if (( lines < 5 )); then
      return 1
    fi
    for f in \
      "$EVID/npu_mem_${profile}${suffix}.json" \
      "$EVID/npu_mem_${profile}${suffix}.receipt.json" \
      "$EVID/server_${profile}${suffix}.log"; do
      [[ -s "$f" ]] || return 1
    done
  done
  return 0
}

FAILED=0
run_task() {
  local label=$1 suffix=$2
  shift 2
  local log="$LOG_DIR/$(date +%Y%m%d-%H%M%S)_${label}.log"

  if [[ "$TASKS" != "all" && ",${TASKS}," != *",${label},"* ]]; then
    echo "[$(date +%H:%M:%S)] SKIP  ${label} (not selected)" | tee -a "$log"
    return 0
  fi

  if [[ "$FORCE" != "1" ]] && task_done "$suffix"; then
    echo "[$(date +%H:%M:%S)] SKIP  ${label} (evidence complete)" | tee -a "$log"
    return 0
  fi

  local attempt=0
  while :; do
    cleanup_env
    if ! wait_free; then
      echo "[$(date +%H:%M:%S)] SKIP  ${label} (cards busy)" | tee -a "$log"
      return 0
    fi

    echo "[$(date +%H:%M:%S)] START ${label} (attempt $((attempt + 1)))" | tee -a "$log"
    env "$@" bash "$COLLECT" "${PROFILES}" >>"$log" 2>&1
    local rc=$?
    if (( rc == 0 )); then
      echo "[$(date +%H:%M:%S)] OK    ${label} log=${log}" | tee -a "$log"
      cleanup_env
      return 0
    fi
    if (( attempt < RETRIES )); then
      attempt=$((attempt + 1))
      echo "[$(date +%H:%M:%S)] RETRY ${label} rc=${rc} (${attempt}/${RETRIES})" | tee -a "$log"
      sleep 30
      continue
    fi
    echo "[$(date +%H:%M:%S)] FAIL  ${label} rc=${rc} log=${log}" | tee -a "$log"
    FAILED=$((FAILED + 1))
    cleanup_env
    return 0
  done
}

echo "== remaining evidence run $(date -Iseconds) =="
echo "repo=$REPO_DIR log_dir=$LOG_DIR force=$FORCE max_wait=$MAX_WAIT"

# Model identity is required by the collector.
: "${TURBO_MODEL:?TURBO_MODEL is not set; source /root/perf_env.sh first}"

run_task turbo_1024 _turbo \
  MODEL="$TURBO_MODEL" MODEL_NAME="Qwen/Qwen-Image-2.1-Turbo" STEPS=8 SUFFIX=_turbo

run_task turbo_2048 _turbo_2048 \
  SIZE=2048 MODEL="$TURBO_MODEL" MODEL_NAME="Qwen/Qwen-Image-2.1-Turbo" STEPS=8 SUFFIX=_turbo_2048

run_task turbo_edit4 _turbo_edit4img \
  MODEL="$TURBO_MODEL" MODEL_NAME="Qwen/Qwen-Image-2.1-Turbo" STEPS=8 \
  TASK=i2i IMAGES=4 SUFFIX=_turbo_edit4img

run_task base_edit4 _edit4img \
  TASK=i2i IMAGES=4 SUFFIX=_edit4img

run_task base_512 _512_t2i \
  WIDTH=512 HEIGHT=512 SUFFIX=_512_t2i

run_task base_1536 _1536_t2i \
  WIDTH=1536 HEIGHT=1536 SUFFIX=_1536_t2i

if [[ "$REPORT" == "1" ]]; then
  echo "== fill_report =="
  cd "$REPO_DIR" && python "$CAMPAIGN/scripts/fill_report.py" --machines a3
fi

if [[ "$PACK" == "1" ]]; then
  tar czf "/root/qwen21_a3_evidence_$(date +%m%d-%H%M).tar.gz" \
    -C "$REPO_DIR" "tests/qwen2.1 temp/evidence" \
    "tests/qwen2.1 temp/results/a3/environment.json" \
    "tests/qwen2.1 temp/results/a3/raw"
  echo "packed: /root/qwen21_a3_evidence_$(date +%m%d-%H%M).tar.gz"
fi

echo "== done: failed=${FAILED} =="
exit "$FAILED"
