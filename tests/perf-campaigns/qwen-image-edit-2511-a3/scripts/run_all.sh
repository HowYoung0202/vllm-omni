#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Container side: setup -> fetch/download model -> collect env -> smoke ->
# verify model snapshot -> latency phases (one server per profile) -> isolated
# memory runs -> fill recipe -> evidence.
#
#   bash run_all.sh
#   bash run_all.sh --skip-smoke
#   bash run_all.sh --skip-memory
#   bash run_all.sh --profiles tp1,sp4
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAMPAIGN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MACHINE="${MACHINE:-a3}"
SKIP_SMOKE=0
SKIP_MEMORY=0
PROFILES_ARG="tp1,tp2,sp2,sp4"

usage() {
  cat <<'EOF'
Usage: bash run_all.sh [options]
  --skip-smoke           skip the TP1 smoke run
  --skip-memory          skip the isolated memory runs (latency tables only)
  --profiles a,b,c       comma list of profiles (default tp1,tp2,sp2,sp4)
  -h, --help             show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-smoke)
      SKIP_SMOKE=1
      shift
      ;;
    --skip-memory)
      SKIP_MEMORY=1
      shift
      ;;
    --profiles)
      [[ $# -ge 2 ]] || { echo "--profiles requires a value" >&2; exit 2; }
      PROFILES_ARG="$2"
      shift 2
      ;;
    --profiles=*)
      PROFILES_ARG="${1#*=}"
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

export REPO_DIR PYTHON_BIN MACHINE
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

OVERVIEW="$("${PYTHON_BIN}" - "${CAMPAIGN_DIR}/campaign.json" "${PROFILES_ARG}" "${SKIP_MEMORY}" <<'PY'
import json
import sys

campaign = json.load(open(sys.argv[1], encoding="utf-8"))
profiles_arg = sys.argv[2].strip()
if not profiles_arg or profiles_arg == "all":
    profiles = list(campaign["profiles"].keys())
else:
    wanted = [item.strip() for item in profiles_arg.split(",") if item.strip()]
    profiles = [name for name in campaign["profiles"] if name in wanted]
skip_memory = sys.argv[3] == "1"
memory_runs = 0 if skip_memory else len(profiles) * len(campaign["memory_table"])
expected_service_starts = len(profiles) + memory_runs
print(
    f"slug={campaign['slug']} model={campaign['model']['hf_id']} "
    f"revision={campaign['model']['revision']} profiles={','.join(profiles)} "
    f"workloads={len(campaign['workloads'])} expected_service_starts={expected_service_starts}"
)
PY
)" || OVERVIEW=""
if [[ -n "${OVERVIEW}" ]]; then
  echo "== run_all overview: ${OVERVIEW} =="
else
  echo "== run_all overview: slug=$(basename "${CAMPAIGN_DIR}") profiles=${PROFILES_ARG} =="
fi

RC=0
echo "== setup_env =="
if ! bash "${SCRIPT_DIR}/setup_env.sh"; then
  echo "setup_env failed; aborting" >&2
  exit 1
fi

echo "== fetch_model =="
if ! bash "${SCRIPT_DIR}/fetch_model.sh"; then
  echo "fetch_model failed; aborting" >&2
  exit 1
fi

echo "== collect_env =="
if ! bash "${SCRIPT_DIR}/collect_env.sh"; then
  echo "collect_env failed; aborting" >&2
  exit 1
fi

if [[ "${SKIP_SMOKE}" != "1" ]]; then
  echo "== smoke =="
  if ! bash "${SCRIPT_DIR}/run_campaign.sh" --smoke; then
    echo "smoke failed; aborting before the full matrix" >&2
    exit 1
  fi
fi

echo "== verify model revision in HF cache =="
if ! bash "${SCRIPT_DIR}/collect_env.sh" --require-snapshot; then
  echo "pinned model revision is not verified in the HF cache; aborting before the full matrix" >&2
  exit 1
fi

echo "== campaign profiles=${PROFILES_ARG} skip_memory=${SKIP_MEMORY} =="
CAMPAIGN_ARGS=(--profile "${PROFILES_ARG}")
if [[ "${SKIP_MEMORY}" == "1" ]]; then
  CAMPAIGN_ARGS+=(--skip-memory)
fi
CAMPAIGN_RC=0
bash "${SCRIPT_DIR}/run_campaign.sh" "${CAMPAIGN_ARGS[@]}" || CAMPAIGN_RC=$?
if [[ "${CAMPAIGN_RC}" -ne 0 ]]; then
  echo "run_campaign finished with errors (rc=${CAMPAIGN_RC}); continuing to fill_recipe and make_evidence" >&2
  if [[ "${RC}" -eq 0 ]]; then RC="${CAMPAIGN_RC}"; fi
fi

echo "== fill_recipe =="
FILL_RC=0
"${PYTHON_BIN}" "${SCRIPT_DIR}/fill_recipe.py" --machine "${MACHINE}" || FILL_RC=$?
if [[ "${FILL_RC}" -ne 0 ]]; then
  echo "fill_recipe failed (rc=${FILL_RC})" >&2
  if [[ "${RC}" -eq 0 ]]; then RC="${FILL_RC}"; fi
fi

echo "== make_evidence =="
EVIDENCE_RC=0
bash "${SCRIPT_DIR}/make_evidence.sh" || EVIDENCE_RC=$?
if [[ "${EVIDENCE_RC}" -ne 0 ]]; then
  echo "make_evidence failed (rc=${EVIDENCE_RC})" >&2
  if [[ "${RC}" -eq 0 ]]; then RC="${EVIDENCE_RC}"; fi
fi

if [[ "${RC}" -ne 0 ]]; then
  echo "run_all finished with errors (rc=${RC})" >&2
else
  echo "run_all finished successfully"
fi
exit "${RC}"
