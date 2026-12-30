# MAGI-2 Ascend 910B (A2) baseline evidence

Raw evidence artifacts for the Ascend 910B (A2) baseline in
`recipes/SandAI/MAGI-2/MAGI-2-NPU.md` (PR #13434).

## Provenance

- Node: `npu-a2-0`, 8 x Ascend 910B3 (64 GB HBM per device)
- Container: `quay.io/ascend/vllm-ascend:nightly-main` (image ID `30d82b1703cc`)
- vLLM: `0.36.0+empty`
- CANN: `9.3.0.P036`
- vLLM-Omni: `0.36.0+a32a4967.npu`, built from `upstream/main` commit `a32a4967`
- Collection date: 2026-12-30 (UTC)
- Original run directory: `npu-a2-0:/mnt/data/omni-ascendtest/magi2-a2-20261230/`

## File mapping

Each case tag corresponds to one row of the `Ascend 910B (A2) end-to-end
baseline` table in `recipes/SandAI/MAGI-2/MAGI-2-NPU.md`.

| Case tag | Baseline table row | Request | Output |
| --- | --- | --- | --- |
| `warmup_1step` | Warmup | Single-step text warmup | 4 s |
| `case1_t2v_4s` | T2V | Text, official recipe prompt | 4 s |
| `case2_d05` | D05 | Structured T2V | 10 s |
| `case3_d01` | D01 | First-frame I2V | 10 s |
| `case4_d02` | D02 | First-frame I2V | 10 s |
| `case5_ref2v` | Ref2V | Video reference | 4 s |

Per-case artifact suffixes (`results/<tag>.<suffix>`):

| Artifact | Purpose |
| --- | --- |
| `.meta` | Submission and completion UTC timestamps, end-to-end elapsed time, and job ID |
| `.job.json` | Server-side job object returned by the API |
| `.final.json` | Terminal job state including metrics and stage durations |
| `.ffprobe.json` | Output frame and stream specification |
| `.peaks.json` | Per-device peak HBM and AICore utilization |
| `.sample.log` | Raw `npu-smi` sampling recorded every 2 seconds |
| `.mp4` | Output video |
| `.curl.err`, `.ffprobe.err` | Stderr captures (empty for all cases) |

Shared files:

| File | Purpose |
| --- | --- |
| `results/summary_peaks.json` | Aggregated per-device peaks across all cases |
| `results/hbm_initial.txt` | HBM state before the run |
| `results/hbm_after_stop.txt` | HBM state after the server stopped |
| `results/server_start.txt` | Server start timestamp |
| `results/server_ready.txt` | Server ready timestamp |
| `results/df_root_final.txt` | Root filesystem usage after the run |
| `logs/driver.log` | Driver lifecycle timestamps and return codes |
| `logs/cases.log` | Submission/result summary for every case |

## Verification

From the branch root:

```bash
sha256sum -c MANIFEST.sha256
ffprobe -v error -count_frames -select_streams v:0 \
  -show_entries stream=nb_read_frames results/case1_t2v_4s.mp4
```

## Server log

The full `server.log` is hundreds of MB and is not included in this branch.
It remains at `npu-a2-0:/mnt/data/omni-ascendtest/magi2-a2-20261230/logs/server.log`
and recorded 0 `EI0001` errors and 0 `ERROR` lines across the entire run.
