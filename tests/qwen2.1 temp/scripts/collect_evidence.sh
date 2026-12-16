#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Collect reproducibility evidence for one resolution: per-request client
# latency, per-die npu-smi baseline/peak, OmniTiming, and a sample image.
#
#   SIZE=1024 bash "tests/qwen2.1 temp/scripts/collect_evidence.sh" all
#   SIZE=2048 bash "tests/qwen2.1 temp/scripts/collect_evidence.sh" all
#   SIZE=2048 bash ... tp1          # single profile
set -uo pipefail

REPO_DIR=${REPO_DIR:-/data/vllm-omni}
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CAMPAIGN="$REPO_DIR/tests/qwen2.1 temp"
DATA_DIR="$REPO_DIR/examples/Qwen-Image-2.1"
EVID="$CAMPAIGN/evidence"
MODEL=${MODEL:-${BASE_MODEL:?}}
MODEL_NAME=${MODEL_NAME:-"Qwen/Qwen-Image-2.1"}
SIZE=${SIZE:-1024}
WIDTH=${WIDTH:-$SIZE}
HEIGHT=${HEIGHT:-$SIZE}
TASK=${TASK:-t2i}
IMAGES=${IMAGES:-1}
STEPS=${STEPS:-50}
N=${N:-5}
RUN_ID=${RUN_ID:-$(date +%Y%m%dT%H%M%S)}
MODEL_REVISION=${MODEL_REVISION:-}
if [ -z "${MODEL_REVISION:-}" ]; then
  case "$MODEL_NAME" in
    *Qwen-Image-2.1-Turbo*) MODEL_REVISION=fc13ba1986fcb905854dc8de2f52eee395f49b5b ;;
    *Qwen-Image-2.1*) MODEL_REVISION=b3179ad355be050328e483a9dfdd9e60cd62adfa ;;
  esac
fi
if [ -z "${SUFFIX:-}" ]; then
  SUFFIX="_${WIDTH}x${HEIGHT}_${TASK}"
  [ "$TASK" = "i2i" ] && SUFFIX="${SUFFIX}_${IMAGES}img"
  [ "$WIDTH" = "1024" ] && [ "$HEIGHT" = "1024" ] && [ "$TASK" = "t2i" ] && SUFFIX=""
fi
PORT_BASE=${PORT_BASE:-$([ "$SIZE" = "1024" ] && echo 18091 || echo 18101)}
if [ "$TASK" = "i2i" ]; then
  DATASET="$DATA_DIR/prompts/edit${IMAGES}.jsonl"
else
  DATASET="$DATA_DIR/prompts/t2i.jsonl"
fi
mkdir -p "$EVID"

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

SAMPLER_PID=""
SERVER_PID=""
cleanup() {
  [ -n "$SAMPLER_PID" ] && kill "$SAMPLER_PID" 2>/dev/null || true
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

wait_health() {
  python - "$1" <<'PY'
import socket, sys, time
port = int(sys.argv[1])
for _ in range(900):
    s = socket.socket(); s.settimeout(1)
    if s.connect_ex(("127.0.0.1", port)) == 0:
        sys.exit(0)
    time.sleep(2)
sys.exit(1)
PY
}

send_requests() {
  python - "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" "${10}" "${11}" <<'PY'
import base64, json, os, sys, time
import requests

(port, model, dataset, evid, label, width, height, steps, task, images, n) = sys.argv[1:12]
port, width, height, steps, images, n = (
    int(port), int(width), int(height), int(steps), int(images), int(n)
)
raw = [json.loads(l) for l in open(dataset, encoding="utf-8")]
rows = (raw * ((n + 1) // len(raw) + 1))[: n + 1]
out = open(f"{evid}/per_request_{label}.jsonl", "w", encoding="utf-8")
base_url = f"http://127.0.0.1:{port}"
url = base_url + ("/v1/images/edits" if task == "i2i" else "/v1/images/generations")

def payload(row):
    return {"model": model, "prompt": row["prompt"], "size": f"{width}x{height}",
            "seed": row.get("seed", 42), "num_inference_steps": steps,
            "true_cfg_scale": 1.0, "response_format": "b64_json"}

def send(row):
    if task == "t2i":
        return requests.post(url, json=payload(row), timeout=1800)
    data = payload(row)
    # JSONL image_paths are relative to <repo>/tests (the perf runner's cwd).
    tests_dir = os.environ.get("REPO_DIR", os.getcwd())
    handles, files = [], []
    try:
        for path in row.get("image_paths", []):
            if not os.path.isabs(path):
                path = os.path.join(tests_dir, path)
            fh = open(path, "rb")
            handles.append(fh)
            files.append(("image", (os.path.basename(path), fh, "image/png")))
        return requests.post(url, data=data, files=files, timeout=1800)
    finally:
        for fh in handles:
            fh.close()

send(rows[0])  # warmup, dropped

for i, row in enumerate(rows[1 : n + 1]):
    t0 = time.perf_counter()
    r = send(row)
    dt = time.perf_counter() - t0
    out.write(json.dumps({"i": i, "status": r.status_code,
                          "latency_s": round(dt, 4)}) + "\n")
    out.flush()
    if i == 0 and r.ok:
        b64 = r.json()["data"][0]["b64_json"]
        open(f"{evid}/sample_{label}.png", "wb").write(base64.b64decode(b64))
out.close()
PY
}

summarize_npu() {
  python - "$1" "$2" "$3" "$4" <<'PY'
import json, re, sys
base_path, peak_path, out_path, devices = sys.argv[1:5]
selected = {int(d) for d in devices.split(",")}
row_re = re.compile(r"^\|\s*\d+\s+(\d+)\s*\|[^|]*\|\s*([^|]+)\|")

def parse(path, keep_max):
    data = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = row_re.match(line)
        if not m:
            continue
        phy = int(m.group(1))
        pairs = re.findall(r"(\d+)\s*/\s*(\d+)", m.group(2))
        if len(pairs) < 2:
            continue
        used = int(pairs[-1][0])
        data[phy] = max(data.get(phy, 0), used) if keep_max else used
    return data

base = parse(base_path, False)
peak = parse(peak_path, True)
res = {}
for phy in sorted(selected):
    b, p = base.get(phy), peak.get(phy)
    res[str(phy)] = {"baseline_mb": b, "peak_mb": p,
                     "delta_mb": (p - b) if (b is not None and p is not None) else None}
open(out_path, "w", encoding="utf-8").write(json.dumps(res, indent=2) + "\n")
print(json.dumps(res))
PY
}

run_profile() {
  local name=$1 devices=$2 ngpus=$3; shift 3
  local extra=("$@")
  local label="${name}${SUFFIX}"
  local port="$PORT_BASE"
  case "$name" in
    tp1) port=$PORT_BASE ;;
    tp2) port=$((PORT_BASE + 1)) ;;
    sp2) port=$((PORT_BASE + 2)) ;;
    sp4) port=$((PORT_BASE + 3)) ;;
  esac

  echo "=== ${label} devices=${devices} port=${port} size=${SIZE} n=${N}"
  npu-smi info > "$EVID/npu_baseline_${label}.txt"

  : > "$EVID/npu_peak_${label}.txt"
  ( while :; do npu-smi info >> "$EVID/npu_peak_${label}.txt"; sleep 2; done ) &
  SAMPLER_PID=$!

  ASCEND_RT_VISIBLE_DEVICES="$devices" \
    python -m vllm_omni.entrypoints.cli.main serve "$MODEL" \
      --omni --host 127.0.0.1 --port "$port" \
      --served-model-name "$MODEL_NAME" \
      --num-gpus "$ngpus" "${extra[@]}" \
      --enforce-eager --trust-remote-code \
      > "$EVID/server_${label}.log" 2>&1 &
  SERVER_PID=$!

  if ! wait_health "$port"; then
    echo "server failed for ${label}; see $EVID/server_${label}.log"
    kill "$SAMPLER_PID" 2>/dev/null || true
    SAMPLER_PID=""
    kill "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
    return 1
  fi

  if ! send_requests "$port" "$MODEL_NAME" "$DATASET" "$EVID" "$label" \
    "$WIDTH" "$HEIGHT" "$STEPS" "$TASK" "$IMAGES" "$N"; then
    echo "request phase failed for ${label}"
    kill "$SAMPLER_PID" 2>/dev/null || true
    SAMPLER_PID=""
    kill "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
    return 1
  fi

  kill "$SAMPLER_PID" 2>/dev/null || true
  wait "$SAMPLER_PID" 2>/dev/null || true
  SAMPLER_PID=""
  npu-smi info > "$EVID/npu_after_${label}.txt"

  summarize_npu "$EVID/npu_baseline_${label}.txt" "$EVID/npu_peak_${label}.txt" \
                "$EVID/npu_mem_${label}.json" "$devices"

  # Keep the per-device schema used by fill_report.py, but attach provenance
  # to every device and write a separate receipt. This distinguishes runs
  # even when their peak values happen to be identical.
  python "$SCRIPT_DIR/annotate_memory.py" \
    --memory "$EVID/npu_mem_${label}.json" \
    --baseline "$EVID/npu_baseline_${label}.txt" \
    --peak "$EVID/npu_peak_${label}.txt" \
    --label "$label" \
    --model "$MODEL" \
    --model-name "$MODEL_NAME" \
    --model-revision "$MODEL_REVISION" \
    --task "$TASK" \
    --width "$WIDTH" --height "$HEIGHT" \
    --steps "$STEPS" --images "$IMAGES" --n "$N" \
    --devices "$devices" \
    --run-id "$RUN_ID"

  grep -h "OmniTiming" "$EVID/server_${label}.log" > "$EVID/omni_timing_${label}.txt" || true

  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
  echo "=== ${label} done"
}

DEVICES_TP1=${DEVICES_TP1:-4}
DEVICES_TP2=${DEVICES_TP2:-4,5}
DEVICES_SP2=${DEVICES_SP2:-4,5}
DEVICES_SP4=${DEVICES_SP4:-4,5,6,7}

TARGET=${1:-all}
case "$TARGET" in
  tp1) run_profile tp1 "$DEVICES_TP1" 1 ;;
  tp2) run_profile tp2 "$DEVICES_TP2" 2 --tensor-parallel-size 2 ;;
  sp2) run_profile sp2 "$DEVICES_SP2" 2 --ulysses-degree 2 --ulysses-mode strict ;;
  sp4) run_profile sp4 "$DEVICES_SP4" 4 --ulysses-degree 4 --ulysses-mode strict ;;
  all)
    run_profile tp1 "$DEVICES_TP1" 1
    run_profile tp2 "$DEVICES_TP2" 2 --tensor-parallel-size 2
    run_profile sp2 "$DEVICES_SP2" 2 --ulysses-degree 2 --ulysses-mode strict
    run_profile sp4 "$DEVICES_SP4" 4 --ulysses-degree 4 --ulysses-mode strict
    ;;
  *) echo "usage: $0 [tp1|tp2|sp2|sp4|all]" >&2; exit 1 ;;
esac
