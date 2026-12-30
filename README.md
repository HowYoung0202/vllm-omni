# MAGI-2 Ascend 910B (A2) baseline evidence

Raw evidence artifacts for the Ascend 910B (A2) baseline in
`recipes/SandAI/MAGI-2/MAGI-2-NPU.md` (PR #13434).

## Provenance

- Node: `npu-a2-0`, 8 x Ascend 910B3 (64 GB HBM per device)
- Container: `quay.io/ascend/vllm-ascend:nightly-main` (image ID `30d82b1703cc`, digest `quay.io/ascend/vllm-ascend@sha256:8975dbede54d1c578d5a3c5ec4eebf4d5ced0cddbfa11fd100faf75f93727c2a`)
- vLLM: `0.36.0+empty`
- CANN: `9.3.0.P036`
- vLLM-Omni: `0.36.0+a32a4967.npu`, built from `upstream/main` commit `a32a4967`
- Collection date: 2026-12-30 (UTC)
- Original run directory: `npu-a2-0:/mnt/data/omni-ascendtest/magi2-a2-20261230/`

Checkpoint revisions:

| Checkpoint | Source | Revision |
| --- | --- | --- |
| `base` | ModelScope `sand-ai/MAGI-2` | `f9f9b55aec31926aa0166dcf259380023eca666c` |
| `text_encoder` | ModelScope `Qwen3.5-27B` | `a6513f1833d295ab9f0202d311e30d8c44d0f5c3` |
| `vae` | HF `Wan-AI/Wan2.2-TI2V-5B` (`Wan2.2_VAE.pth`) | No revision metadata (single-file direct download) |
| `ear_vae` | HF `earlab/EAR_VAE` | `5950873f1bca6d105fb873af8b68f43b05380093` |
| `turbo_vae` | HF `sand-ai/MAGI-2-TurboVAED` | `e71461270f40d2d3f0105961213ba959e06d668b` |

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
| `case5_ref2v` | Ref2V | Video reference (`results/case1_t2v_4s.mp4`) | 4 s |

The Ref2V reference clip is `results/case1_t2v_4s.mp4`, the output of `case1_t2v_4s`.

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
| `scripts/run_case.sh` | Exact per-case request command and `extra_params` source of truth |
| `scripts/run_all_cases.sh` | Exact per-case request commands and `extra_params` source of truth |
| `scripts/start_server.sh` | Full `vllm serve` launch command |
| `scripts/driver.sh` | Serial run and sampling orchestrator |
| `scripts/parse_sample.py` | `peaks` parser |
| `logs/server_argv_head.log` | First 100 lines of `server.log` |
| `logs/driver.log` | Driver lifecycle timestamps and return codes |
| `logs/cases.log` | Submission/result summary for every case |

`logs/server_argv_head.log` was captured from the pressure-stage server restart
at 13:15:29Z (tee overwrite). The launch command is the same
`scripts/start_server.sh` as the baseline and the argv is byte-for-byte
identical; for the baseline, per-case binding is carried by
`results/*.final.json` and `scripts/start_server.sh`.

`results/server_start.txt` (13:15:00Z) was overwritten by the pressure-stage
restart. Baseline startup latency evidence is in `logs/driver.log` (`SRV_PID`
09:22:35Z -> `HEALTH-OK` 09:24:35Z = 120 s).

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
