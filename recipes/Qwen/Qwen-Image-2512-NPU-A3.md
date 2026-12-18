# Qwen-Image-2512 on Ascend A3

> Text-to-image serving on one 16-card Atlas 800I A3 node with vLLM-Omni v0.34.0.

## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen-Image-2512`](https://huggingface.co/Qwen/Qwen-Image-2512)
- Task: text-to-image
- Mode: OpenAI-compatible online serving (`/v1/images/generations`)
- Hardware: Atlas 800I A3, Ascend 910B family, 64 GB HBM per die
- Maintainer: Community
- Measurement scope: A3 only, image `quay.io/ascend/vllm-omni:v0.34.0-a3`. Other
  hardware and images are out of scope.

## When to use this recipe

Use it to evaluate Qwen-Image-2512 text-to-image serving latency and scaling on
one A3 node: TP1/TP2/SP2/SP4, the official aspect ratios, and the 2048x2048
extreme probe.

## Supported model contract

| Item | Contract |
| - | - |
| Tasks | Text-to-image (t2i) |
| Endpoint | `/v1/images/generations` |
| Pipeline | `QwenImagePipeline` |
| Resolutions | 1328x1328 (1:1), 1664x928 (16:9), 928x1664 (9:16), 1472x1104 (4:3), 1104x1472 (3:4), 1584x1056 (3:2), 1056x1584 (2:3); plus a 2048x2048 extreme probe |
| Steps | 50 |
| CFG | `true_cfg_scale=4.0` (model default); no negative prompt |
| Deployment profiles | TP1 (1 die), TP2 (2-die TP), SP2/SP4 (Ulysses SP) |
| Server | `vllm serve <model> --omni --enforce-eager --trust-remote-code --vae-use-tiling` |

### Fixed inputs and sample counts

| Workload group | Input file | Seeds | Measured N | Warmup |
| - | - | - | -: | -: |
| Official aspect ratios (7 resolutions) | `t2i.jsonl` (first 10) | 42–51 | 10 | 1 |
| 2048x2048 extreme probe | `t2i.jsonl` (first 10) | 42–51 | 10 | 1 |

Each workload uses one warmup request and concurrency 1. Peak HBM/die is
measured separately: for each memory-table row, a fresh server runs one warmup
request and two measured requests of that workload. The 2048x2048 extreme tier
is the final workload in the same matrix. The prompts used for the tables are
internal test assets; the automation harness is not synced to the repository.

## References

- GPU recipe: [`Qwen-Image-2512.md`](/recipes/Qwen/Qwen-Image-2512.md)
- Benchmark client: [`diffusion_benchmark_serving.py`](/benchmarks/diffusion/diffusion_benchmark_serving.py)
- Supported models: [`supported_models.md`](/docs/models/supported_models.md)
- Diffusion feature matrix: [`diffusion_features.md`](/docs/user_guide/diffusion_features.md)

## Hardware

| Item | A3 |
| - | - |
| Accelerator | Ascend A3 |
| Physical cards | 16 |
| Dies per card (count) | 2 |
| HBM per die | 64 GB |
| Visible dies per profile | 1 (TP1), 2 (TP2/SP2), 4 (SP4) |
| Interconnect | HCCS |
| Qualification scope | Single node; exclusive selected dies; align `npu-smi` before/after on shared hosts |

## Software environment

<!-- fill:begin software-env -->
_Not measured yet: this table is filled by the measurement run._
<!-- fill:end software-env -->

## Command

### Checkpoint

```bash
pip install -U huggingface_hub

# Optional: pre-cache the pinned revision in the standard HF cache.
hf download Qwen/Qwen-Image-2512 \
  --revision 25468b98e3276ca6700de15c6628e51b7de54a26
```

These commands can run on the host before the container starts; the
HF-cache mount below makes them visible to `vllm serve`.

`vllm serve` resolves the public model ID from the standard HF cache or
downloads it when online. If `HF_HUB_OFFLINE=1`, the cache must already
contain the pinned revision; otherwise unset it or pre-download the model
first.

### Environment

```bash
export IMAGE=quay.io/ascend/vllm-omni:v0.34.0-a3

docker run --rm --name vllm-omni-npu --shm-size=64g \
  --device /dev/davinci0 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v /data:/data -p 8091:8091 -it "$IMAGE" bash
```

The HF-cache mount makes host downloads visible to `vllm serve`. For
TP2/SP2/SP4, recreate the container with the matching
`--device /dev/davinciN` flags; SP4 needs `davinci0` through `davinci3`.
The `/data` mount is an optional workspace; the public-ID quickstart does
not read models from it.

### Start the server (TP1)

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# ASCEND_RT_VISIBLE_DEVICES: comma-separated die ids matching docker --device; TP1=0, TP2/SP2=0,1, SP4=0,1,2,3.
export ASCEND_RT_VISIBLE_DEVICES=0

export PORT=8091

vllm serve Qwen/Qwen-Image-2512 \
  --revision 25468b98e3276ca6700de15c6628e51b7de54a26 \
  --omni --host 0.0.0.0 --port "$PORT" \
  --served-model-name Qwen/Qwen-Image-2512 \
  --num-gpus 1 --enforce-eager --trust-remote-code --vae-use-tiling
```

All measurements use 50 steps, `true_cfg_scale=4.0`, and no negative prompt.

### Scale out

| Profile | Example visible dies | `--num-gpus` | Additional flags |
| - | - | -: | - |
| TP1 | `0` | 1 | — |
| TP2 | `0,1` | 2 | `--tensor-parallel-size 2` |
| SP2 | `0,1` | 2 | `--ulysses-degree 2 --ulysses-mode strict` |
| SP4 | `0,1,2,3` | 4 | `--ulysses-degree 4 --ulysses-mode strict` |

All profiles add `--vae-use-tiling`: VAE decode tiling keeps the decode
memory peak within 64 GB/die (required for SP2/SP4 and 2048x2048).

Use `npu-smi` to pick free dies; set `ASCEND_RT_VISIBLE_DEVICES` to those
visible dies and recreate the container with the matching
`--device /dev/davinciN` flags.

## Reproducibility

- **Image and versions**: tag `quay.io/ascend/vllm-omni:v0.34.0-a3`, digest in the
  measured-environment table; vLLM-Omni is the upstream `v0.34.0` tag
  (`06a28821a`), vLLM 0.34.0. Collect the pullable manifest digest with:

  ```bash
  docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 \
    --format '{{index .RepoDigests 0}}'
  ```

  `RepoDigests` is the immutable registry digest; use it to confirm the image
  matches the one used for the measurements. Docker's `.Id` is a local config
  hash and is not comparable across machines.

- **Model revision**: the quickstart uses the public model ID. Pin
  `Qwen/Qwen-Image-2512@25468b98e3276ca6700de15c6628e51b7de54a26`
  for comparable measurements, alongside the image digest.
- **Scope**: only A3 on `quay.io/ascend/vllm-omni:v0.34.0-a3` is in scope;
  other hardware and images are out of scope.

## Benchmarks (measured)

This section reports measured online-serving performance on one A3 node with 16
physical cards; each profile uses 1, 2, or 4 visible dies. It covers
Qwen-Image-2512 (50 steps) across the official aspect ratios and the 2048x2048
extreme tier.

**Purpose**: quantify text-to-image latency and speedups across TP1, TP2, SP2,
and SP4, and show how resolution affects latency.

**Method**: prompts are fixed. Each workload sends one warmup request (dropped;
it absorbs first-use kernel compilation), then N measured requests at
concurrency 1. Client-side end-to-end latency is recorded with the median as the
primary metric; P95/P99 and QPS are retained in the evidence bundle, and peak
memory is summarized below. The server is started separately for TP1, TP2, SP2,
and SP4; table values are medians for that configuration.

**Steps**:

1. Start the server: `vllm serve <model> --omni --enforce-eager --trust-remote-code --vae-use-tiling`
   (VAE decode tiling keeps the decode peak within 64 GB/die), adding `--num-gpus`,
   `--tensor-parallel-size`, or the Ulysses flags for the chosen profile, and
   wait for the port;
2. Send requests per workload: text-to-image via `/v1/images/generations` at
   the official aspect ratios and at 2048x2048;
3. After one warmup per workload, measure N requests and write the raw result
   records;
4. Record the latency and memory summaries.

**How values are computed**: latency is the client-side end-to-end median over
the measured requests after one discarded warmup, in seconds (s). Peak HBM/die
is the mean per-die `npu-smi` maximum during the run, in GB (1 GB = 1024 MB).
Only rows with collected `npu-smi` evidence are listed.

The Peak HBM/die table is measured separately from the latency tables. Each row
starts a fresh server for that profile and runs the workload with one warmup
request and two measured requests (same resolution, steps, and CFG); the value
is the mean per-die `npu-smi` maximum during that run. The latency tables use
the same workloads with N measured requests.

### Reproducing a workload

Manifests are JSONL files with one JSON object per line. The fields used here
are `prompt` (required), `seed` (optional), and `image_paths` (a list of
condition-image paths for edit tasks). Only keys outside the reserved set
(`prompt`, `width`, `height`, `num_inference_steps`, `seed`, `image_paths`,
`image_urls`, `video_paths`, `video_urls`) are passed through unchanged via
`extra_body`; reserved keys keep their own roles, so a manifest `width`
overrides the command-line value.

Let the manifest have L rows. Request i (zero-based) uses row i mod L with that
row's `prompt` and `seed`; when N is at most L this is the first N rows, and when
N exceeds L the rows cycle in order. Width, height, and steps are client CLI
flags applied to every request, while CFG is passed through `--extra-body`. The
CLI `--seed 42` in the commands below is used only when the manifest has no
`seed` field.

The command below uses 1328x1328; for another workload, replace `--width` and
`--height` with its width and height from the latency table below.

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --endpoint /v1/images/generations --dataset custom \
  --dataset-path <t2i-manifest.jsonl> --task t2i \
  --model Qwen/Qwen-Image-2512 --host 127.0.0.1 --port 8091 \
  --num-prompts 10 --max-concurrency 1 --warmup-requests 1 \
  --width 1328 --height 1328 --num-inference-steps 50 --seed 42 \
  --extra-body '{"true_cfg_scale": 4.0}'
```

The manifests used for the measured tables are not distributed with this
repository, so the table values are reproducible only with those same inputs;
the command above reproduces the method with any manifest in this format.

### Measured environment

<!-- fill:begin measured-env -->
_Not measured yet: this table is filled by the measurement run._
<!-- fill:end measured-env -->

### Text-to-image latency (s, median)

<!-- fill:begin t2i-latency -->
_Not measured yet: this table is filled by the measurement run._
<!-- fill:end t2i-latency -->

### Peak HBM per die (npu-smi)

<!-- fill:begin peak-hbm -->
_Not measured yet: this table is filled by the measurement run._
<!-- fill:end peak-hbm -->

## Notes

- **Memory**: the NPU response does not provide `usage.peak_memory_mb`; memory is
  not taken from the response. Use the per-die `npu-smi` peak described above.
- **Memory table**: `Peak HBM/die` is the mean per-die `npu-smi` maximum across the dies used by one test; `NPU dies` is the die count. On shared cards the peak includes baseline/neighbour memory.
- **Memory vs parallelism**: Ulysses (SP) shards the sequence/tokens, not the weights; every rank still holds the full text encoder/DiT/VAE. At batch 1 the activation share is small, so per-die memory should be read alongside the parallelism mode.
- **2048x2048 extreme tier**: measured as the final workload in the matrix; memory is reported from the per-die `npu-smi` peak.
- **Output samples**: output `PNG` images are archived only for the `t2i_1328x1328`
  latency workload (10 requests × TP1/TP2/SP2/SP4 = 40 images); the other
  seven latency workloads (28 successful cells) are timing-only
  (latency/memory summaries archived, no retained output images). This is
  controlled by `sample_workloads` to bound evidence size and collection time.
- **Resolution scope**: the seven aspect ratios are the official model-card
  recommendations; 2048x2048 is an extreme probe beyond that list.
- **Quality scope**: this recipe covers latency, speedup, and memory only;
  no PSNR/LPIPS or paired input/output quality check is claimed.
- **Limits**: single machine, single measurement session, shared host;
  run-to-run variation is not isolated.

## Supported features

| Capability | Status | Notes |
| - | - | - |
| Text-to-image serving | Supported | OpenAI-compatible `/v1/images/generations` via `QwenImagePipeline` |
| Official aspect ratios | See the latency table above | 1328x1328, 1664x928, 928x1664, 1472x1104, 1104x1472, 1584x1056, 1056x1584; plus a 2048x2048 extreme probe |
| TP1 / TP2 / SP2 / SP4 serving | See the latency table above | TP2 is tensor-parallel; SP2/SP4 are Ulysses |

See [`diffusion_features.md`](/docs/user_guide/diffusion_features.md) for the shared
feature guide.

## Additional resources

- [Qwen-Image-2512.md](/recipes/Qwen/Qwen-Image-2512.md) — GPU guide
- [NPU installation](/docs/getting_started/installation/npu.md)
