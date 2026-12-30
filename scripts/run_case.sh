#!/bin/bash
# run_case.sh — submit one /v1/videos request with npu-smi sampling, poll, download, ffprobe
# usage: run_case.sh <tag> <seconds> <steps> <prompt_literal|file:<path>> [image_path] [video_path] [extra_json]
set -u
TAG=$1; SECONDS_REQ=$2; STEPS=$3; PROMPT_SRC=$4
IMAGE=${5:-}; VIDEO=${6:-}; EXTRA=${7:-'{}'}
URL=http://127.0.0.1:8000/v1/videos
RES=/work/results
mkdir -p "$RES"

# prompt: literal or file:
if [[ "$PROMPT_SRC" == file:* ]]; then
  PROMPT=$(cat "${PROMPT_SRC#file:}")
else
  PROMPT=$PROMPT_SRC
fi

# --- start npu-smi sampler ---
SMP=$RES/$TAG.sample.log
( while :; do echo "== $(date -u +%FT%TZ)" >> "$SMP"; npu-smi info >> "$SMP" 2>&1; sleep 2; done ) &
SAMPLER_PID=$!
trap "kill $SAMPLER_PID 2>/dev/null" EXIT

T0=$(date -u +%s); date -u +"submit_utc=%FT%TZ" > "$RES/$TAG.meta"

# --- POST ---
ARGS=( -sS --noproxy '*' -X POST "$URL" --fail-with-body
  --form-string "prompt=$PROMPT"
  -F model=auto -F size=1280x720 -F "seconds=$SECONDS_REQ" -F fps=25
  -F seed=42 -F "num_inference_steps=$STEPS"
  --form-string "extra_params=$EXTRA" )
[[ -n "$IMAGE" ]] && ARGS+=( -F "input_reference=@$IMAGE" )
[[ -n "$VIDEO" ]] && ARGS+=( -F "input_references=@$VIDEO" )

HTTP_JOB=$(curl "${ARGS[@]}" 2>"$RES/$TAG.curl.err")
CURL_RC=$?
echo "$HTTP_JOB" > "$RES/$TAG.job.json"
echo "post_rc=$CURL_RC" >> "$RES/$TAG.meta"
if [[ $CURL_RC -ne 0 || -z "$HTTP_JOB" ]]; then
  echo "POST-FAILED rc=$CURL_RC err=$(cat "$RES/$TAG.curl.err")" >> "$RES/$TAG.meta"; exit 3
fi

ID=$(python -c "import json,sys;print(json.load(open('$RES/$TAG.job.json'))['id'])" 2>/dev/null)
if [[ -z "${ID:-}" ]]; then
  echo "NO-JOB-ID" >> "$RES/$TAG.meta"; exit 4
fi
echo "job_id=$ID" >> "$RES/$TAG.meta"

# --- poll ---
FINAL=""
while :; do
  JOB=$(curl -sS --noproxy '*' "$URL/$ID" 2>/dev/null) || { sleep 3; continue; }
  ST=$(echo "$JOB" | python -c "import json,sys;print(json.load(sys.stdin).get('status',''))" 2>/dev/null)
  case "$ST" in
    queued|in_progress|running) sleep 3 ;;
    completed) FINAL="$JOB"; break ;;
    *) FINAL="$JOB"; echo "$ST" > "$RES/$TAG.final_status"; break ;;
  esac
done
echo "$FINAL" > "$RES/$TAG.final.json"
T1=$(date -u +%s)
echo "e2e_elapsed_s=$((T1-T0)) done_utc=$(date -u +%FT%TZ)" >> "$RES/$TAG.meta"

ST_FINAL=$(echo "$FINAL" | python -c "import json,sys;print(json.load(sys.stdin).get('status',''))" 2>/dev/null)

# --- download content ---
if [[ "$ST_FINAL" == "completed" ]]; then
  HTTPCODE=$(curl -sS --noproxy '*' -w '%{http_code}' -o "$RES/$TAG.mp4" "$URL/$ID/content" 2>/dev/null)
  echo "content_http=$HTTPCODE" >> "$RES/$TAG.meta"
  MP4=$RES/$TAG.mp4
  SZ=$(stat -c%s "$MP4" 2>/dev/null || echo 0)
  echo "mp4_bytes=$SZ" >> "$RES/$TAG.meta"
  # sha256
  sha256sum "$MP4" >> "$RES/$TAG.meta"
  # ffprobe
  /work/bin/ffprobe -v error -count_frames \
    -show_entries stream=codec_name,codec_type,width,height,r_frame_rate,nb_read_frames,sample_rate,channels \
    -of json "$MP4" > "$RES/$TAG.ffprobe.json" 2>"$RES/$TAG.ffprobe.err"
  echo "ffprobe_rc=$?" >> "$RES/$TAG.meta"
fi
kill $SAMPLER_PID 2>/dev/null
echo "=== $TAG meta ==="; cat "$RES/$TAG.meta"
