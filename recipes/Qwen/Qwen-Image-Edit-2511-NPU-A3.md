# Qwen-Image-Edit-2511 on Ascend A3

> Multi-image edit serving on one 16-card Atlas 800I A3 node with vLLM-Omni v0.34.0.

## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen-Image-Edit-2511`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
- Task: multi-image edit
- Mode: OpenAI-compatible online serving (`/v1/images/edits`)
- Hardware: Atlas 800I A3, Ascend 910B family, 64 GB HBM per die
- Maintainer: Community
- Measurement scope: A3 only, image `quay.io/ascend/vllm-omni:v0.34.0-a3`. Other
  hardware and images are out of scope.

## When to use this recipe

Use it to evaluate Qwen-Image-Edit-2511 multi-image edit serving latency and
scaling on one A3 node: TP1/TP2/SP2/SP4, 1024x1024 (native reference size) and
2048x2048 (extreme tier), and 1/2/3 condition images.

## Supported model contract

| Item | Contract |
| - | - |
| Tasks | Multi-image edit (i2i) |
| Endpoint | `/v1/images/edits` |
| Pipeline | `QwenImageEditPlusPipeline` (accepts up to 4 condition images) |
| Condition images | 1–3 per request in this test (`ref1.png`, `ref2.png`, `ref3.png`, each 1024x1024) |
| Resolutions | 1024x1024 (native reference-image size), 2048x2048 (extreme tier) |
| Steps | 40 |
| CFG | `true_cfg_scale=4.0`, `guidance_scale=1.0`; no negative prompt |
| Deployment profiles | TP1 (1 die), TP2 (2-die TP), SP2/SP4 (Ulysses SP) |
| Server | `vllm serve <model> --omni --enforce-eager --trust-remote-code` |

### Fixed inputs and sample counts

| Workload group | Input file | Seeds | Measured N | Warmup |
| - | - | - | -: | -: |
| Multi-image edit, 1 image | `edit1.jsonl` (5) | 1234–1238 | 10 | 1 |
| Multi-image edit, 2 images | `edit2.jsonl` (3) | 1334–1336 | 10 | 1 |
| Multi-image edit, 3 images | `edit3.jsonl` (3) | 2334–2336 | 10 | 1 |

Each workload uses one warmup request and concurrency 1. Peak HBM/die is
measured separately: for each memory-table row, a fresh server runs one warmup
request and two measured requests of that workload. Each resolution runs the
1-, 2-, and 3-condition-image workloads. `N` counts requests, so the client
cycles the prompts when `N` is larger than the manifest size. Condition images
are 1024x1024. The prompts and condition images used for the tables are
internal test assets; the automation harness is not synced to the repository.

## References

- GPU recipe (Qwen-Image-Edit family): [`Qwen-Image-Edit.md`](/recipes/Qwen/Qwen-Image-Edit.md)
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
hf download Qwen/Qwen-Image-Edit-2511 \
  --revision 6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9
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

vllm serve Qwen/Qwen-Image-Edit-2511 \
  --revision 6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9 \
  --omni --host 0.0.0.0 --port "$PORT" \
  --served-model-name Qwen/Qwen-Image-Edit-2511 \
  --num-gpus 1 --enforce-eager --trust-remote-code
```

All measurements use 40 steps, `true_cfg_scale=4.0`, `guidance_scale=1.0`,
and no negative prompt.

### Scale out

| Profile | Example visible dies | `--num-gpus` | Additional flags |
| - | - | -: | - |
| TP1 | `0` | 1 | — |
| TP2 | `0,1` | 2 | `--tensor-parallel-size 2` |
| SP2 | `0,1` | 2 | `--ulysses-degree 2 --ulysses-mode strict` |
| SP4 | `0,1,2,3` | 4 | `--ulysses-degree 4 --ulysses-mode strict` |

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
  `Qwen/Qwen-Image-Edit-2511@6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9`
  for comparable measurements, alongside the image digest.
- **Scope**: only A3 on `quay.io/ascend/vllm-omni:v0.34.0-a3` is in scope;
  other hardware and images are out of scope.

## Benchmarks (measured)

This section reports measured online-serving performance on one A3 node with 16
physical cards; each profile uses 1, 2, or 4 visible dies. It covers
Qwen-Image-Edit-2511 (40 steps) across multi-image edit workloads at 1024x1024
and 2048x2048 with 1, 2, and 3 condition images.

**Purpose**: quantify multi-image edit latency and speedups across TP1, TP2,
SP2, and SP4, and show how resolution and the condition-image count affect
latency.

**Method**: prompts and condition images are fixed. Each workload sends one
warmup request (dropped; it absorbs first-use kernel compilation), then N
measured requests at concurrency 1. Client-side end-to-end latency is recorded
with the median as the primary metric; P95/P99 and QPS are retained in the
evidence bundle, and peak memory is summarized below. The server is started
separately for TP1, TP2, SP2, and SP4; table values are medians for that
configuration.

**Steps**:

1. Start the server: `vllm serve <model> --omni --enforce-eager --trust-remote-code`,
   adding `--num-gpus`, `--tensor-parallel-size`, or the Ulysses flags for the
   chosen profile, and wait for the port;
2. Send requests per workload: multi-image edit via `/v1/images/edits` (1–3
   condition images) at 1024x1024 and 2048x2048;
3. After one warmup per workload, measure N requests and write the raw result
   records;
4. Record the latency and memory summaries.

**How values are computed**: latency is the client-side end-to-end median over
the measured requests after one discarded warmup, in seconds (s). Peak HBM/die
is the mean per-die `npu-smi` maximum during the run, in GB (1 GB = 1024 MB).
Only rows with collected `npu-smi` evidence are listed.

The Peak HBM/die table is measured separately from the latency tables. Each row
starts a fresh server for that profile and runs the workload with one warmup
request and two measured requests (same resolution, condition-image count,
steps, and CFG); the value is the mean per-die `npu-smi` maximum during that
run. The latency tables use the same workloads with N measured requests.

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

The command below uses 1024x1024; for 2048x2048, set
`--width 2048 --height 2048`. Whether a manifest row has 1, 2, or 3 condition
images is determined by its `image_paths` list.

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --endpoint /v1/images/edits --dataset custom \
  --dataset-path <edit-manifest.jsonl> --task i2i \
  --model Qwen/Qwen-Image-Edit-2511 --host 127.0.0.1 --port 8091 \
  --num-prompts 10 --max-concurrency 1 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 40 --seed 42 \
  --extra-body '{"true_cfg_scale": 4.0, "guidance_scale": 1.0}'
```

The manifests and condition images used for the measured tables are not
distributed with this repository, so the table values are reproducible only
with those same inputs; the command above reproduces the method with any
manifest in this format.

### Measured environment

<!-- fill:begin measured-env -->
_Not measured yet: this table is filled by the measurement run._
<!-- fill:end measured-env -->

### Multi-image edit latency (s, median)

<!-- fill:begin edit-latency -->
_Not measured yet: this table is filled by the measurement run._
<!-- fill:end edit-latency -->

### Peak HBM per die (npu-smi)

<!-- fill:begin peak-hbm -->
_Not measured yet: this table is filled by the measurement run._
<!-- fill:end peak-hbm -->

## Notes

- **Memory**: the NPU response does not provide `usage.peak_memory_mb`; memory is
  not taken from the response. Use the per-die `npu-smi` peak described above.
- **Memory table**: `Peak HBM/die` is the mean per-die `npu-smi` maximum across the dies used by one test; `NPU dies` is the die count. On shared cards the peak includes baseline/neighbour memory.
- **Memory vs parallelism**: Ulysses (SP) shards the sequence/tokens, not the weights; every rank still holds the full text encoder/DiT/VAE. At batch 1 the activation share is small, so per-die memory should be read alongside the parallelism mode.
- **2048x2048 extreme tier**: measured in the same test matrix; memory is reported from the per-die `npu-smi` peak.
- **Resolution scope**: 1024x1024 is the native reference-image size; 2048x2048 is the extreme tier.
- **Condition-image counts**: the test covers 1, 2, and 3 condition images
  (`ref1.png`–`ref3.png`); the pipeline accepts up to 4.
- **Quality scope**: this recipe covers latency, speedup, and memory only;
  no PSNR/LPIPS or paired input/output quality check is claimed.
- **Limits**: single machine, single measurement session, shared host;
  run-to-run variation is not isolated.

## Supported features

| Capability | Status | Notes |
| - | - | - |
| Multi-image edit serving | Supported | OpenAI-compatible `/v1/images/edits` via `QwenImageEditPlusPipeline`; up to 4 condition images |
| Condition-image counts | Supported | 1, 2, and 3 condition images (`ref1.png`–`ref3.png`) |
| Resolution ladder | See the latency table above | 1024x1024 (native reference-image size) and 2048x2048 (extreme tier) |
| TP1 / TP2 / SP2 / SP4 serving | See the latency table above | TP2 is tensor-parallel; SP2/SP4 are Ulysses |

See [`diffusion_features.md`](/docs/user_guide/diffusion_features.md) for the shared
feature guide.

## Additional resources

- [Qwen-Image-Edit.md](/recipes/Qwen/Qwen-Image-Edit.md) — GPU guide for the Qwen-Image-Edit family
- [NPU installation](/docs/getting_started/installation/npu.md)
