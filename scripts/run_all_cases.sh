#!/bin/bash
# run_all_cases.sh — stage 2 serial: warmup + 5 official cases
set -u
source /work/venv/bin/activate
export PATH=/work/bin:$PATH
export HOME=/work/home HF_HOME=/work/hf_cache XDG_CACHE_HOME=/work/xdg_cache TMPDIR=/tmp
cd /work

echo "=== WARMUP (1 step, 4s) ==="
bash /work/scripts/run_case.sh warmup_1step 4 1 "Wind moves the branches in a blue forest. Leaves rustle and a bird calls." '' '' '{}' || echo WARMUP-FAIL

echo "=== CASE1: official recipe 4s T2V (16 steps) ==="
bash /work/scripts/run_case.sh case1_t2v_4s 4 16 "Wind moves the branches in a blue forest. Leaves rustle and a bird calls." '' '' '{}' || echo CASE1-FAIL

echo "=== CASE2: D05 10s structured T2V ==="
bash /work/scripts/run_case.sh case2_d05 10 16 file:/work/inputs/sample_enhanced_t2v.json '' '' '{"resolution":"720p","aspect_ratio":"16:9"}' || echo CASE2-FAIL

echo "=== CASE3: D01 10s first-frame I2V ==="
bash /work/scripts/run_case.sh case3_d01 10 16 file:/work/inputs/sample_000.txt /work/inputs/sample_000.jpeg '' '{"resolution":"720p","aspect_ratio":"16:9","first_frame":0}' || echo CASE3-FAIL

echo "=== CASE4: D02 10s first-frame I2V ==="
bash /work/scripts/run_case.sh case4_d02 10 16 file:/work/inputs/sample_001.txt /work/inputs/sample_001.jpeg '' '{"resolution":"720p","aspect_ratio":"16:9","first_frame":0}' || echo CASE4-FAIL

echo "=== CASE5: 4s Ref2V (case1 output as video ref) ==="
bash /work/scripts/run_case.sh case5_ref2v 4 16 "Follow the camera movement of ref_1 through a snowy park. Add soft wind." '' /work/results/case1_t2v_4s.mp4 '{"first_frame":false,"reference_groups":[{"video":0}]}' || echo CASE5-FAIL

echo ALL-CASES-DONE
