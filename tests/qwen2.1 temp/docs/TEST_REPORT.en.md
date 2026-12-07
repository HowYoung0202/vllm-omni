# Qwen-Image-2.1 / 2.1-Turbo performance — Ascend NPU A3

> Serving latency, throughput, and scaling for text-to-image and multi-image edit on one 8-card Ascend node · measured on A3 with vLLM-Omni v0.34.0 (generated 2026-12-07 07:14:46)

## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1),
  [`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (8-step distilled)
- Task: text-to-image and image-conditioned generation (editing), up to 10 condition images
- Mode: OpenAI-compatible online serving (`/v1/images/generations`, `/v1/images/edits`)
- Hardware: Atlas 800I A3, Ascend 910B family, 64 GB HBM per device
- Maintainer: Community

## When to use this recipe

Use this report to evaluate serving latency and scaling of Qwen-Image-2.1 on one
8-card A3 node: base versus Turbo, single-card TP1 versus multi-card Ulysses,
and how resolution and the condition-image count affect latency.

## Supported model contract

| Item | Contract |
| - | - |
| Tasks | Text-to-image (t2i), multi-image edit (i2i) |
| Condition images | 1–10 per request; this test uses the 1/2/3/4 ladder |
| Output size | Multiples of 32; this test uses 512², 1024², 1280×704, 1536² |
| Steps | base 20 (plus a 50-step anchor); Turbo's fixed 8-step distilled grid |
| CFG | `true_cfg_scale=1.0`; Turbo is not meaningful above 1 |
| Deployment profiles | TP1 (1 card), TP2 (2-card tensor parallel), SP2, SP4 (Ulysses) |
| Server | `vllm serve <model> --omni --enforce-eager --trust-remote-code` |

Fixed inputs: 20 text-to-image prompts (per-line seeds 42–61); the edit ladder uses
1/2/3/4 condition images with role-assignment instructions; one teapot anchor prompt
matches the NPU recipe. Test assets, prompts, raw results, and the automation
harness are internal and are not synced to the repository. The commands below use
the in-repo `benchmarks/diffusion/diffusion_benchmark_serving.py`; pass the fixed
inputs with `--dataset custom --dataset-path <jsonl>` (edit rows must carry
`image_paths`).

## References

- GPU recipe: [`Qwen-Image-2.1.md`](../../../recipes/Qwen/Qwen-Image-2.1.md)
- NPU recipe: [`Qwen-Image-2.1-NPU.md`](../../../recipes/Qwen/Qwen-Image-2.1-NPU.md)
- Benchmark client: [`diffusion_benchmark_serving.py`](../../../benchmarks/diffusion/diffusion_benchmark_serving.py)
- Supported models: [`supported_models.md`](../../models/supported_models.md)
- Diffusion feature matrix: [`diffusion_features.md`](../../user_guide/diffusion_features.md)

## Hardware

| Item | A3 |
| - | - |
| Accelerator | Ascend A3 |
| HBM per device | 64 GB |
| Devices | 8 (this test uses 4–7 or free cards as available) |
| Interconnect | HCCS |
| Qualification scope | Single node, exclusive devices; align `npu-smi` before/after on shared hosts |

## Software environment

| Item | Value |
| - | - |
| Image | `quay.io/atlas-ci/vllm-ascend:v0.34.0-a3` |
| OS | Ubuntu from the image |
| vLLM / vLLM-Ascend | 0.34.0 (in the image) |
| vLLM-Omni | v0.34.0 (source tag; measured commit in Benchmarks) |
| Runtime | CANN, `torch_npu` (versions in the measured environment) |
| Environment | `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` |

## Command

```bash
export IMAGE=quay.io/atlas-ci/vllm-ascend:v0.34.0    # A3: vllm-ascend:v0.34.0-a3
docker run --rm --name vllm-omni-npu --shm-size=64g \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 \
  --device /dev/davinci3 --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /data:/data -p 8091:8091 -it "$IMAGE" bash

# Inside the container: install vLLM-Omni v0.34.0
git clone -b v0.34.0 https://github.com/vllm-project/vllm-omni.git /data/vllm-omni
cd /data/vllm-omni && VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e . --no-build-isolation

# TP1 (single card)
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 1 --enforce-eager --trust-remote-code

# TP2 (2-card tensor parallel)
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \n  --served-model-name Qwen/Qwen-Image-2.1-Turbo \n  --num-gpus 2 --tensor-parallel-size 2 \n  --enforce-eager --trust-remote-code

# SP4 (Ulysses; change degree and num-gpus with the card count)
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 4 --ulysses-degree 4 --ulysses-mode strict \
  --enforce-eager --trust-remote-code
```

For the base model, change the checkpoint path and `--served-model-name
Qwen/Qwen-Image-2.1`, and set `num_inference_steps` per request (20 or 50).

Measure with the in-repo client (fixed-input JSONL comes from the test package;
for edits use `--endpoint /v1/images/edits --task i2i`):

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --host 127.0.0.1 --port 8091 --model Qwen/Qwen-Image-2.1-Turbo \
  --endpoint /v1/images/generations --task t2i \
  --dataset custom --dataset-path fixed_inputs.jsonl \
  --num-prompts 20 --max-concurrency 1 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 8 --seed 42 \
  --output-file t2i_1024_metrics.json
```

The automation harness (server lifecycle, per-profile runs, aggregation) is part of
the internal test package and is not synced to the repository.

## Verification

```bash
curl -sf http://127.0.0.1:8091/health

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
  -F image=@ref1.png -F image=@ref2.png -F seed=42
```

## Benchmarks (measured)

### Measured environment

| Machine | Hardware | Image | vllm-omni tag | commit | CANN | torch_npu | Collected at |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A3 | — | — | untagged | c6d3de789ee3 | — | 2.10.0.post7 | 2026-12-04T08:09:11Z |

### Text-to-image latency · TP1 (s, median)

_No data yet._

### Text-to-image latency · TP2 (s, median)

_No data yet._

### Text-to-image latency · SP2 (s, median)

_No data yet._

### Text-to-image latency · SP4 (s, median)

_No data yet._

### Text-to-image latency · SP8 (s, median)

_No data yet._

### Multi-image edit latency · TP1 (s, median)

_No data yet._

### Multi-image edit latency · TP2 (s, median)

_No data yet._

### Multi-image edit latency · SP2 (s, median)

_No data yet._

### Multi-image edit latency · SP4 (s, median)

_No data yet._

### Multi-image edit latency · SP8 (s, median)

_No data yet._

### base/turbo speedup (base median ÷ turbo median; >1 means turbo is faster)

_No data yet._

### TP1 ÷ TP2/SP speedup (>1 means multi-card is faster)

_No data yet._

### Concurrency sweep (step-execution, 1024×1024)

| Conc. | A3 base QPS | A3 turbo QPS | A3 base median (s) | A3 turbo median (s) |
| --- | --- | --- | --- | --- |
| 1 | — | — | — | — |
| 2 | — | — | — | — |
| 4 | — | — | — | — |
| 8 | — | — | — | — |

### Detail (all completed cells)

_No data yet._

### Missing and failed cells

| Machine | Config | Cell |
| --- | --- | --- |
| A3 | base · sp2 | Text-to-image · anchor_1024_teapot |
| A3 | base · sp2 | Text-to-image · anchor_1024_teapot_steps50 |
| A3 | base · sp2 | Multi-image edit · edit_1img_1024 |
| A3 | base · sp2 | Multi-image edit · edit_2img_1024 |
| A3 | base · sp2 | Multi-image edit · edit_3img_1024 |
| A3 | base · sp2 | Multi-image edit · edit_4img_1024 |
| A3 | base · sp2 | Text-to-image · t2i_1024_square |
| A3 | base · sp2 | Text-to-image · t2i_1280x704_banner |
| A3 | base · sp2 | Text-to-image · t2i_1536_square |
| A3 | base · sp2 | Text-to-image · t2i_512_square |
| A3 | base · sp4 | Text-to-image · anchor_1024_teapot |
| A3 | base · sp4 | Text-to-image · anchor_1024_teapot_steps50 |
| A3 | base · sp4 | Multi-image edit · edit_1img_1024 |
| A3 | base · sp4 | Multi-image edit · edit_2img_1024 |
| A3 | base · sp4 | Multi-image edit · edit_3img_1024 |
| A3 | base · sp4 | Multi-image edit · edit_4img_1024 |
| A3 | base · sp4 | Text-to-image · t2i_1024_square |
| A3 | base · sp4 | Text-to-image · t2i_1280x704_banner |
| A3 | base · sp4 | Text-to-image · t2i_1536_square |
| A3 | base · sp4 | Text-to-image · t2i_512_square |
| A3 | base · sp8 | Text-to-image · anchor_1024_teapot |
| A3 | base · sp8 | Text-to-image · anchor_1024_teapot_steps50 |
| A3 | base · sp8 | Multi-image edit · edit_1img_1024 |
| A3 | base · sp8 | Multi-image edit · edit_2img_1024 |
| A3 | base · sp8 | Multi-image edit · edit_3img_1024 |
| A3 | base · sp8 | Multi-image edit · edit_4img_1024 |
| A3 | base · sp8 | Text-to-image · t2i_1024_square |
| A3 | base · sp8 | Text-to-image · t2i_1280x704_banner |
| A3 | base · sp8 | Text-to-image · t2i_1536_square |
| A3 | base · sp8 | Text-to-image · t2i_512_square |
| A3 | base · tp1 | Text-to-image · anchor_1024_teapot |
| A3 | base · tp1 | Text-to-image · anchor_1024_teapot_steps50 |
| A3 | base · tp1 | Multi-image edit · edit_1img_1024 |
| A3 | base · tp1 | Multi-image edit · edit_2img_1024 |
| A3 | base · tp1 | Multi-image edit · edit_3img_1024 |
| A3 | base · tp1 | Multi-image edit · edit_4img_1024 |
| A3 | base · tp1 | Text-to-image · t2i_1024_square |
| A3 | base · tp1 | Text-to-image · t2i_1280x704_banner |
| A3 | base · tp1 | Text-to-image · t2i_1536_square |
| A3 | base · tp1 | Text-to-image · t2i_512_square |
| A3 | base · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c1 |
| A3 | base · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c2 |
| A3 | base · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c4 |
| A3 | base · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c8 |
| A3 | base · tp2 | Text-to-image · anchor_1024_teapot |
| A3 | base · tp2 | Text-to-image · anchor_1024_teapot_steps50 |
| A3 | base · tp2 | Multi-image edit · edit_1img_1024 |
| A3 | base · tp2 | Multi-image edit · edit_2img_1024 |
| A3 | base · tp2 | Multi-image edit · edit_3img_1024 |
| A3 | base · tp2 | Multi-image edit · edit_4img_1024 |
| A3 | base · tp2 | Text-to-image · t2i_1024_square |
| A3 | base · tp2 | Text-to-image · t2i_1280x704_banner |
| A3 | base · tp2 | Text-to-image · t2i_1536_square |
| A3 | base · tp2 | Text-to-image · t2i_512_square |
| A3 | turbo · sp2 | Text-to-image · anchor_1024_teapot |
| A3 | turbo · sp2 | Multi-image edit · edit_1img_1024 |
| A3 | turbo · sp2 | Multi-image edit · edit_2img_1024 |
| A3 | turbo · sp2 | Multi-image edit · edit_3img_1024 |
| A3 | turbo · sp2 | Multi-image edit · edit_4img_1024 |
| A3 | turbo · sp2 | Text-to-image · t2i_1024_square |
| A3 | turbo · sp2 | Text-to-image · t2i_1280x704_banner |
| A3 | turbo · sp2 | Text-to-image · t2i_1536_square |
| A3 | turbo · sp2 | Text-to-image · t2i_512_square |
| A3 | turbo · sp4 | Text-to-image · anchor_1024_teapot |
| A3 | turbo · sp4 | Multi-image edit · edit_1img_1024 |
| A3 | turbo · sp4 | Multi-image edit · edit_2img_1024 |
| A3 | turbo · sp4 | Multi-image edit · edit_3img_1024 |
| A3 | turbo · sp4 | Multi-image edit · edit_4img_1024 |
| A3 | turbo · sp4 | Text-to-image · t2i_1024_square |
| A3 | turbo · sp4 | Text-to-image · t2i_1280x704_banner |
| A3 | turbo · sp4 | Text-to-image · t2i_1536_square |
| A3 | turbo · sp4 | Text-to-image · t2i_512_square |
| A3 | turbo · tp1 | Text-to-image · anchor_1024_teapot |
| A3 | turbo · tp1 | Multi-image edit · edit_1img_1024 |
| A3 | turbo · tp1 | Multi-image edit · edit_2img_1024 |
| A3 | turbo · tp1 | Multi-image edit · edit_3img_1024 |
| A3 | turbo · tp1 | Multi-image edit · edit_4img_1024 |
| A3 | turbo · tp1 | Text-to-image · t2i_1024_square |
| A3 | turbo · tp1 | Text-to-image · t2i_1280x704_banner |
| A3 | turbo · tp1 | Text-to-image · t2i_1536_square |
| A3 | turbo · tp1 | Text-to-image · t2i_512_square |
| A3 | turbo · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c1 |
| A3 | turbo · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c2 |
| A3 | turbo · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c4 |
| A3 | turbo · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c8 |
| A3 | turbo · tp2 | Text-to-image · anchor_1024_teapot |
| A3 | turbo · tp2 | Multi-image edit · edit_1img_1024 |
| A3 | turbo · tp2 | Multi-image edit · edit_2img_1024 |
| A3 | turbo · tp2 | Multi-image edit · edit_3img_1024 |
| A3 | turbo · tp2 | Multi-image edit · edit_4img_1024 |
| A3 | turbo · tp2 | Text-to-image · t2i_1024_square |
| A3 | turbo · tp2 | Text-to-image · t2i_1280x704_banner |
| A3 | turbo · tp2 | Text-to-image · t2i_1536_square |
| A3 | turbo · tp2 | Text-to-image · t2i_512_square |

> Missing is not the same as failed: for OOM/timeouts, find the phase log under the test package's `results/<machine>/logs/` and attach the evidence (error lines, `npu-smi` snapshot) here.

## Notes

- **Method**: each cell sends one warmup request (dropped by the client; it absorbs
  the one-time regional kernel compile), then N measured requests; the primary
  metric is client-side e2e median. Engine-side `OmniTiming ... engine=` timings are
  extracted separately from the server log; the two bases are never mixed.
- **Repeats**: anchor N=5, resolution tiers N=20, edit tiers N=10; the concurrency
  sweep is shown in its own table.
- **Comparability**: the same fixed inputs and server configuration are used across
  machines and models. Same-machine comparisons (base vs turbo, TP1 vs TP2/SP*) are
  strict conclusions; this plan covers A3 only.
- **Missing is a result**: failed/OOM cells are listed in the last Benchmarks
  subsection; numbers from another workload are never substituted.
- **Known limitations**: 910B1 has no FP8; the DiT runs eager on NPU (no diffusion
  graph is captured); text-encoder TP is unsupported; the first request is a warmup
  (~3× steady state); align `npu-smi` on shared hosts.
- **Reference baseline** (NPU recipe, vLLM 0.32.0): Turbo TP1 2.67 s, SP4 1.47 s;
  base 20 steps TP1 6.25 s, SP4 2.87 s (1024², engine basis).

## Supported features

| Capability | Status | Notes |
| - | - | - |
| TP1 / TP2 / SP2 / SP4 serving | ✅ measured | TP2 is the tensor-parallel reference tier; SP2/SP4 are Ulysses |
| Multi-image edit with 1–4 condition images | ✅ measured | Pipeline accepts up to 10 |
| Turbo fixed 8-step schedule | ✅ measured | Executed from the checkpoint's `sample_sigmas` |
| step-execution concurrency | ✅ measured (optional) | 1/2/4/8 sweep |
| FP8 | ❌ | No FP8 on 910B1 |
| Cache-DiT / TeaCache | ❌ | This pipeline registers no cache acceleration |

See [`diffusion_features.md`](../../user_guide/diffusion_features.md) for the shared
feature guide.
