#!/bin/bash
# driver.sh — autonomous stage1+2 runner inside container (survives local machine restarts)
DRIVER_LOG=/work/logs/driver.log
RES=/work/results
{
echo "== driver started $(date -u +%FT%TZ) pid $$ =="

# safety: never double-start a server
if pgrep -f "vllm.entrypoints.cli.main serve" > /dev/null; then
  echo "ABORT: existing server process found"; exit 9
fi

# --- stage 1: server ---
setsid nohup bash /work/scripts/start_server.sh > /work/logs/server_nohup.log 2>&1 < /dev/null &
SRV_PID=$!
echo "SRV_PID=$SRV_PID $(date -u +%FT%TZ)"

while true; do
  if ! kill -0 $SRV_PID 2>/dev/null; then
    echo "SERVER-DEAD $(date -u +%FT%TZ) elapsed_s=$(( $(date -u +%s) - $(date -u -d "$(grep -oE '^[0-9-]+T[0-9:]+Z' $RES/server_start.txt 2>/dev/null || date -u +%FT%TZ)" +%s 2>/dev/null || echo 0) ))"
    tail -30 /work/logs/server.log
    exit 8
  fi
  CODE=$(curl -s -o /dev/null -w "%{http_code}" --noproxy '*' --max-time 5 http://127.0.0.1:8000/health 2>/dev/null)
  if [ "$CODE" = "200" ]; then
    echo "HEALTH-OK $(date -u +%FT%TZ)"
    date -u +"server_ready_utc=%FT%TZ" > $RES/server_ready.txt
    npu-smi info > $RES/hbm_initial.txt 2>&1
    break
  fi
  sleep 15
done

sleep 5
# --- stage 2: serial cases ---
bash /work/scripts/run_all_cases.sh >> /work/logs/cases.log 2>&1
echo "cases_rc=$? $(date -u +%FT%TZ)"

# --- peaks summary ---
for f in $RES/*.sample.log; do
  [ -e "$f" ] || continue
  tag=$(basename "$f" .sample.log)
  python /work/scripts/parse_sample.py "$f" > "$RES/$tag.peaks.json" 2>/dev/null
done
python - <<'PYEOF'
import json, glob, os
out = {}
for p in sorted(glob.glob('/work/results/*.peaks.json')):
    tag = os.path.basename(p).replace('.peaks.json', '')
    try:
        out[tag] = json.load(open(p))
    except Exception as e:
        out[tag] = {"error": str(e)}
json.dump(out, open('/work/results/summary_peaks.json', 'w'), indent=1)
print("summary_peaks written:", len(out))
PYEOF

# --- polite stop of OUR server only (own pid namespace) ---
kill -TERM -- -$SRV_PID 2>/dev/null || kill $SRV_PID 2>/dev/null
sleep 10
pgrep -f "vllm.entrypoints.cli.main serve" > /dev/null && {
  pkill -TERM -f "vllm.entrypoints.cli.main serve"; sleep 8
  pkill -KILL -f "vllm.entrypoints.cli.main serve" 2>/dev/null
}
echo "server stopped $(date -u +%FT%TZ)"
npu-smi info > $RES/hbm_after_stop.txt 2>&1
df -h / > $RES/df_root_final.txt

echo "DRIVER-ALL-DONE $(date -u +%FT%TZ)"
} >> $DRIVER_LOG 2>&1
