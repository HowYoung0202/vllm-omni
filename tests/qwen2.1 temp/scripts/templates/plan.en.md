## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1),
  [`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (8-step distilled)
- Task: text-to-image and multi-image edit (up to 10 condition images)
- Mode: OpenAI-compatible online serving (`/v1/images/generations`, `/v1/images/edits`)
- Hardware: Atlas 800I A3, Ascend 910B family, 64 GB HBM per die
- Maintainer: Community
- Measurement scope: A3 only, image `quay.io/ascend/vllm-omni:v0.34.0-a3`. The
  910B1 / vLLM 0.32.0 numbers in `Qwen-Image-2.1-NPU.md` are historical
  references and are **not measurements from this image**; A2/A5 are out of scope.

## When to use this recipe

Use it to evaluate Qwen-Image-2.1 serving latency and scaling on one A3 node:
base versus Turbo, 1/2/4-card tensor or sequence parallelism, and the effect of
resolution and the condition-image count.

## Supported model contract

| Item | Contract |
| - | - |
| Tasks | Text-to-image (t2i), multi-image edit (i2i) |
| Condition images | 1–10 per request; this test uses the 1/2/3/4 ladder |
| Output size | Multiples of 32; this test uses 512², 1024², 1280×704, 1536², plus a 2048² extreme probe |
| Steps | base 20 (plus a 50-step anchor); Turbo's fixed 8-step distilled grid |
| CFG | `true_cfg_scale=1.0`; Turbo is not meaningful above 1 |
| Deployment profiles | TP1 (1 card), TP2 (2-card TP), SP2, SP4 (Ulysses) |
| Server | `vllm serve <model> --omni --enforce-eager --trust-remote-code` |

### Fixed inputs and sample counts

| Workload group | Input file | Seeds | Measured N | Warmup |
| - | - | - | -: | -: |
| T2I resolution ladder (512²/1024²/1280×704/1536²) | `t2i.jsonl` (20) | 42–61 | 20 | 1 |
| 2048² extreme probe (separate run) | `t2i.jsonl` (first 5) | 42–46 | 5 | 1 |
| Teapot anchor | `anchor_teapot.jsonl` (1) | 42 | 5 | 1 |
| Teapot 50-step anchor (base only) | `anchor_teapot.jsonl` | 42 | 5 | 1 |
| Multi-image edit, 1 image | `edit1.jsonl` (5) | 1234–1238 | 10 | 1 |
| Multi-image edit, 2 images | `edit2.jsonl` (3) | 1334–1336 | 10 | 1 |
| Multi-image edit, 3 images | `edit3.jsonl` (3) | 2334–2336 | 10 | 1 |
| Multi-image edit, 4 images | `edit4.jsonl` (3) | 2234–2236 | 10 | 1 |

Test assets, prompts, raw results, and the automation harness are internal and are
not synced to the repository; this document records the reproducible method and
where the evidence lives.

## References

- GPU recipe: [`Qwen-Image-2.1.md`](/recipes/Qwen/Qwen-Image-2.1.md)
- NPU recipe (910B1 historical reference): [`Qwen-Image-2.1-NPU.md`](/recipes/Qwen/Qwen-Image-2.1-NPU.md)
- Benchmark client: [`diffusion_benchmark_serving.py`](/benchmarks/diffusion/diffusion_benchmark_serving.py)
- Supported models: [`supported_models.md`](/docs/models/supported_models.md)
- Diffusion feature matrix: [`diffusion_features.md`](/docs/user_guide/diffusion_features.md)
- Measurement data: [`results/a3`](https://github.com/HowYoung0202/vllm-omni/tree/qwen21-npu-perf-v034/tests/qwen2.1%20temp/results/a3)

## Hardware

| Item | A3 |
| - | - |
| Accelerator | Ascend A3 |
| HBM per die | 64 GB |
| Physical cards | 16 |
| Visible dies per profile | 1 (TP1), 2 (TP2/SP2), 4 (SP4) |
| Interconnect | HCCS |
| Qualification scope | Single node, exclusive selected cards; align `npu-smi` before/after on shared hosts |

## Software environment

| Item | Value |
| - | - |
| Image | `quay.io/ascend/vllm-omni:v0.34.0-a3` (digest in the measured environment) |
| OS | Ubuntu from the image |
| vLLM / vLLM-Ascend | 0.34.0 (in the image) |
| vLLM-Omni | v0.34.0 (upstream `vllm-project/vllm-omni` tag `v0.34.0`, commit `06a28821a`) |
| Runtime | CANN 9.3.0, `torch_npu` 2.10.0.post7, PyTorch 2.10.0+cpu, `triton_ascend` 3.6.0.post2 |
| Driver | Ascend HDK 25.5.0 |
| Environment | `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` |

## Command

Required tools: `git`, `docker`, `curl`, `tar`, `jq`, `base64`, `python3`.

### 1. Start the container (TP1 example)

```bash
docker run --rm --name vllm-omni-npu --shm-size=64g \
  --device /dev/davinci0 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /data:/data -p 8091:8091 -it quay.io/ascend/vllm-omni:v0.34.0-a3 bash
```

This is the single-die TP1 example. For TP2/SP2/SP4, add the matching
`--device /dev/davinciN` flags; see the profile table below.

### 2. Install vLLM-Omni and client dependencies

```bash
git clone -b v0.34.0 https://github.com/vllm-project/vllm-omni.git /data/vllm-omni
cd /data/vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e . --no-build-isolation
pip install pandas pillow aiohttp tqdm requests
```

### 3. Replay inputs

The internal test package provides `examples/Qwen-Image-2.1/`. If it is absent,
download the r3 evidence bundle and copy the replay inputs:

```bash
curl -L -o /tmp/qwen21-evidence.tar.gz \
  https://github.com/HowYoung0202/vllm-omni/releases/download/qwen21-a3-evidence-20261208-r4/qwen21_a3_evidence_20261208_r4.tar.gz
mkdir -p /tmp/qwen21-evidence
tar -xzf /tmp/qwen21-evidence.tar.gz -C /tmp/qwen21-evidence
export REPO_ROOT="$(pwd)"
export QWEN21_ROOT="$REPO_ROOT/examples/Qwen-Image-2.1"
export ASSETS="$QWEN21_ROOT/assets"
export PROMPTS="$QWEN21_ROOT/prompts"

cp -r "/tmp/qwen21-evidence/replay/examples/Qwen-Image-2.1" examples/
```

Run all client commands from `/data/vllm-omni` (the repository root). The
manifests are `$PROMPTS/...`; edit `image_paths` are
repo-root-relative.

### 4. Start the server (TP1)

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0

vllm serve Qwen/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 1 --enforce-eager --trust-remote-code
```

`Qwen/Qwen-Image-2.1-Turbo` is the public model ID. To serve the base model,
use `Qwen/Qwen-Image-2.1` and set 20 steps per request.

### Serve profiles

| Profile | Example visible dies | `--num-gpus` | Additional flags |
| - | - | -: | - |
| TP1 | `0` | 1 | — |
| TP2 | `0,1` | 2 | `--tensor-parallel-size 2` |
| SP2 | `0,1` | 2 | `--ulysses-degree 2 --ulysses-mode strict` |
| SP4 | `0-3` | 4 | `--ulysses-degree 4 --ulysses-mode strict` |

The die ids above are examples. Use `npu-smi` to pick free dies, set
`ASCEND_RT_VISIBLE_DEVICES` to those visible dies, and add the matching
`--device /dev/davinciN` flags to `docker run`.

### Benchmark client

Text-to-image (20 prompts, one warmup discarded):

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --host 127.0.0.1 --port 8091 --model Qwen/Qwen-Image-2.1-Turbo \
  --endpoint /v1/images/generations --task t2i \
  --dataset custom --dataset-path "$PROMPTS/t2i.jsonl" \
  --num-prompts 20 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 8 --seed 42 \
  --output-file t2i_1024_metrics.json
```

Multi-image edit (10 prompts, one warmup discarded):

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --host 127.0.0.1 --port 8091 --model Qwen/Qwen-Image-2.1-Turbo \
  --endpoint /v1/images/edits --task i2i \
  --dataset custom \
  --dataset-path "$PROMPTS/edit4.jsonl" \
  --num-prompts 10 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 8 --seed 42 \
  --output-file edit4_metrics.json
```

## Verification

```bash
# Wait for the server, then check the health endpoint
until curl -sf http://127.0.0.1:8091/health; do sleep 5; done

curl -sS -X POST http://127.0.0.1:8091/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen-Image-2.1-Turbo",
       "prompt":"A ceramic teapot on a wooden table",
       "size":"1024x1024","seed":42,"true_cfg_scale":1.0}' \
  | jq -r '.data[0].b64_json' | base64 -d > out.png

# Multi-image edit
curl -sS -X POST http://127.0.0.1:8091/v1/images/edits \
  -F model=Qwen/Qwen-Image-2.1-Turbo \
  -F 'prompt=Picture 1 is the subject, Picture 2 is the background. Combine them into one coherent image.' \
  -F image=@"$ASSETS/ref1.png" -F image=@"$ASSETS/ref2.png" -F seed=42 \
  | jq -r '.data[0].b64_json' | base64 -d > edit.png
```

The edit images come from the replay fixtures. Run this from the repository root.
`out.png` and `edit.png` are non-empty PNG files (`test -s out.png`), and
the API returns `200` with `data[0].b64_json`.

## Reproducibility

- **Image and versions**: tag `quay.io/ascend/vllm-omni:v0.34.0-a3`, digest in the
  measured-environment table; vLLM-Omni is the upstream `v0.34.0` tag
  (`06a28821a`), vLLM 0.34.0. Collect the digest with:

  ```bash
  docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 \
    --format '{{.Id}} {{index .RepoDigests 0}}'
  ```

- **Measurement definition**: one warmup request per workload (dropped; absorbs
  first-use compilation), then N measured requests from the fixed-input table at
  concurrency 1. The primary metric is the client-side end-to-end median, with
  P95/P99 and QPS; engine-side `OmniTiming ... engine=` values are extracted
  separately and never mixed with the client basis. Only fully successful
  (`failed=0`) records are used.
- **Evidence**: the PR attachment contains:
  - `results/a3/raw/*.json` — benchmark records behind the tables (N=20/10/5);
  - `evidence/per_request_*.jsonl` — 5-request probes with `i`, `status`, `latency_s`;
  - `evidence/npu_mem_*.json` — per-device `baseline_mb`, `peak_mb`, `delta_mb`;
  - `evidence/omni_timing_*.txt` — server-side `OmniTiming` lines;
  - `evidence/sample_*.jpg` — output previews at the original dimensions;
  - `environment.json`, `image_digest.txt`, `model_*.txt`, and `SHA256SUMS`.
- **How to check**: run `sha256sum -c SHA256SUMS`; compare the image digest and
  model revisions with the measured environment; for each table cell, use the
  newest `raw/` record with `failed_requests=0` and compare `latency_median`;
  confirm the probe files have five `status=200` rows (their median is a spot
  check, not the table N); check `delta = peak - baseline`; and match sample
  dimensions to the workload.
- **Scope**: only A3 was remeasured on v0.34.0; A2/A5 and the 910B1 numbers are
  historical and must not be read as measurements from this image.

<!-- BENCHMARKS -->

## Notes

- **TP2 observation**: on this A3 node TP2 is about 1.5× faster than TP1, which
  differs from the 910B1 recipe's historical "TP2 ≈ TP1" result; treat it as a
  hardware/version observation and re-measure on one machine before drawing a
  conclusion.
- **Memory**: the NPU response does not provide `usage.peak_memory_mb`; the
  detail column cannot support memory claims. Use the `npu-smi` baseline/peak
  method described in Reproducibility.
- **Memory table**: values are averaged across the dies used by one test; resolution and task come from the collection parameters (no suffix means 1024² text-to-image); `Devices` is the die count; `avg delta = avg peak − avg baseline`, and delta is the number to use on shared cards; Total delta is the sum across the dies of a test.
- **Memory vs parallelism**: Ulysses (SP) shards the sequence/tokens, not the weights; every rank still holds the full text encoder/DiT/VAE. At batch 1 the activation share is small, so SP4's per-die delta is close to TP1, while TP2 is clearly lower because it shards weights. SP4 buys latency, not per-die memory; by total delta, SP2/SP4 are higher.
- **2048² extreme tier**: run separately; SP4 remains the fastest tier at 2048², with memory from `npu-smi` baseline/peak.
- **Limits**: single machine, single measurement session, shared host;
  differences below about 5% are noise, especially the 512² four-card cell.
- **Reference baseline (historical)**: the Turbo TP1 2.67 s, SP4 1.47 s and base
  TP1 6.25 s, SP4 2.87 s in `Qwen-Image-2.1-NPU.md` come from 910B1 / vLLM
  0.32.0, not from this image.

## Supported features

| Capability | Status | Notes |
| - | - | - |
| TP1 / TP2 / SP2 / SP4 serving | ✅ measured on A3 | TP2 is the tensor-parallel reference; SP2/SP4 are Ulysses |
| Multi-image edit with 1–4 condition images | ✅ measured on A3 | Pipeline accepts up to 10 |
| Turbo fixed 8-step schedule | ✅ measured on A3 | Executed from the checkpoint's `sample_sigmas` |
| FP8 | ❌ | No FP8 on 910B family |
| Cache-DiT / TeaCache | ❌ | This pipeline registers no cache acceleration |

See [`diffusion_features.md`](/docs/user_guide/diffusion_features.md) for the shared
feature guide.

## Additional resources

- [Qwen-Image-2.1.md](/recipes/Qwen/Qwen-Image-2.1.md) — GPU guide (CUDA graphs, FP8, prefix KV cache)
- [Qwen-Image-2.1-NPU.md](/recipes/Qwen/Qwen-Image-2.1-NPU.md) — 910B1 historical NPU reference
- [NPU installation](/docs/getting_started/installation/npu.md)
- Measurement evidence: [results/a3](https://github.com/HowYoung0202/vllm-omni/tree/qwen21-npu-perf-v034/tests/qwen2.1%20temp/results/a3)
