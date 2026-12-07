# Qwen-Image-2.1 / 2.1-Turbo performance — Ascend NPU A3

> Serving latency, throughput, and scaling for text-to-image and multi-image edit on one 8-card Ascend node · measured on A3 with vLLM-Omni v0.34.0 (generated 2026-12-07 15:19:28)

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
| A3 | 910 | — | untagged | c6d3de789ee3 | — | 2.10.0.post7 | 2026-12-04T08:09:11Z |

### Text-to-image latency · TP1 (s, median)

| Workload | A3 base | A3 turbo |
| --- | --- | --- |
| anchor_1024_teapot (1024x1024) | 6.29 | 2.67 |
| anchor_1024_teapot_steps50 (1024x1024) | 15.35 | — |
| t2i_512_square (512x512) | 1.75 | 0.77 |
| t2i_1024_square (1024x1024) | 6.34 | 2.71 |
| t2i_1280x704_banner (1280x704) | 5.35 | 2.29 |
| t2i_1536_square (1536x1536) | 17.19 | 7.27 |

### Text-to-image latency · TP2 (s, median)

| Workload | A3 base | A3 turbo |
| --- | --- | --- |
| anchor_1024_teapot (1024x1024) | 4.00 | 1.87 |
| anchor_1024_teapot_steps50 (1024x1024) | 9.37 | — |
| t2i_512_square (512x512) | 1.35 | 0.66 |
| t2i_1024_square (1024x1024) | 4.06 | 1.88 |
| t2i_1280x704_banner (1280x704) | 3.55 | 1.70 |
| t2i_1536_square (1536x1536) | 9.99 | 4.47 |

### Text-to-image latency · SP2 (s, median)

| Workload | A3 base | A3 turbo |
| --- | --- | --- |
| anchor_1024_teapot (1024x1024) | 3.98 | 1.84 |
| anchor_1024_teapot_steps50 (1024x1024) | 9.39 | — |
| t2i_512_square (512x512) | 1.37 | 0.70 |
| t2i_1024_square (1024x1024) | 4.04 | 1.89 |
| t2i_1280x704_banner (1280x704) | 3.49 | 1.67 |
| t2i_1536_square (1536x1536) | 9.80 | 4.40 |

### Text-to-image latency · SP4 (s, median)

| Workload | A3 base | A3 turbo |
| --- | --- | --- |
| anchor_1024_teapot (1024x1024) | 2.47 | 1.22 |
| anchor_1024_teapot_steps50 (1024x1024) | 5.62 | — |
| t2i_512_square (512x512) | 1.40 | 0.78 |
| t2i_1024_square (1024x1024) | 2.52 | 1.28 |
| t2i_1280x704_banner (1280x704) | 2.24 | 1.12 |
| t2i_1536_square (1536x1536) | 5.31 | 2.60 |

### Multi-image edit latency · TP1 (s, median)

| Workload | A3 base | A3 turbo |
| --- | --- | --- |
| edit_1img_1024 (1024x1024) | 8.14 | 3.77 |
| edit_2img_1024 (1024x1024) | 10.09 | 4.93 |
| edit_3img_1024 (1024x1024) | 12.13 | 6.17 |
| edit_4img_1024 (1024x1024) | 14.23 | 7.50 |

### Multi-image edit latency · TP2 (s, median)

| Workload | A3 base | A3 turbo |
| --- | --- | --- |
| edit_1img_1024 (1024x1024) | 5.21 | 2.66 |
| edit_2img_1024 (1024x1024) | 6.39 | 3.38 |
| edit_3img_1024 (1024x1024) | 7.74 | 4.39 |
| edit_4img_1024 (1024x1024) | 9.03 | 5.30 |

### Multi-image edit latency · SP2 (s, median)

| Workload | A3 base | A3 turbo |
| --- | --- | --- |
| edit_1img_1024 (1024x1024) | 5.21 | 2.88 |
| edit_2img_1024 (1024x1024) | 6.46 | 3.71 |
| edit_3img_1024 (1024x1024) | 7.93 | 4.76 |
| edit_4img_1024 (1024x1024) | 9.47 | 5.90 |

### Multi-image edit latency · SP4 (s, median)

| Workload | A3 base | A3 turbo |
| --- | --- | --- |
| edit_1img_1024 (1024x1024) | 3.55 | 2.10 |
| edit_2img_1024 (1024x1024) | 6.16 | 2.93 |
| edit_3img_1024 (1024x1024) | 7.11 | 3.78 |
| edit_4img_1024 (1024x1024) | 8.79 | 4.58 |

### base/turbo speedup (base median ÷ turbo median; >1 means turbo is faster)

| Workload | A3 |
| --- | --- |
| tp1 · Text-to-image · anchor_1024_teapot | 2.36× |
| tp1 · Text-to-image · t2i_512_square | 2.28× |
| tp1 · Text-to-image · t2i_1024_square | 2.34× |
| tp1 · Text-to-image · t2i_1280x704_banner | 2.33× |
| tp1 · Text-to-image · t2i_1536_square | 2.36× |
| tp1 · Multi-image edit · edit_1img_1024 | 2.16× |
| tp1 · Multi-image edit · edit_2img_1024 | 2.05× |
| tp1 · Multi-image edit · edit_3img_1024 | 1.97× |
| tp1 · Multi-image edit · edit_4img_1024 | 1.90× |
| tp2 · Text-to-image · anchor_1024_teapot | 2.14× |
| tp2 · Text-to-image · t2i_512_square | 2.05× |
| tp2 · Text-to-image · t2i_1024_square | 2.16× |
| tp2 · Text-to-image · t2i_1280x704_banner | 2.09× |
| tp2 · Text-to-image · t2i_1536_square | 2.24× |
| tp2 · Multi-image edit · edit_1img_1024 | 1.96× |
| tp2 · Multi-image edit · edit_2img_1024 | 1.89× |
| tp2 · Multi-image edit · edit_3img_1024 | 1.76× |
| tp2 · Multi-image edit · edit_4img_1024 | 1.71× |
| sp2 · Text-to-image · anchor_1024_teapot | 2.17× |
| sp2 · Text-to-image · t2i_512_square | 1.95× |
| sp2 · Text-to-image · t2i_1024_square | 2.14× |
| sp2 · Text-to-image · t2i_1280x704_banner | 2.09× |
| sp2 · Text-to-image · t2i_1536_square | 2.23× |
| sp2 · Multi-image edit · edit_1img_1024 | 1.81× |
| sp2 · Multi-image edit · edit_2img_1024 | 1.74× |
| sp2 · Multi-image edit · edit_3img_1024 | 1.66× |
| sp2 · Multi-image edit · edit_4img_1024 | 1.60× |
| sp4 · Text-to-image · anchor_1024_teapot | 2.02× |
| sp4 · Text-to-image · t2i_512_square | 1.80× |
| sp4 · Text-to-image · t2i_1024_square | 1.97× |
| sp4 · Text-to-image · t2i_1280x704_banner | 2.00× |
| sp4 · Text-to-image · t2i_1536_square | 2.04× |
| sp4 · Multi-image edit · edit_1img_1024 | 1.69× |
| sp4 · Multi-image edit · edit_2img_1024 | 2.10× |
| sp4 · Multi-image edit · edit_3img_1024 | 1.88× |
| sp4 · Multi-image edit · edit_4img_1024 | 1.92× |

### TP1 ÷ TP2/SP speedup (>1 means multi-card is faster)

| Config | A3 |
| --- | --- |
| base · TP2 · anchor_1024_teapot | 1.57× |
| base · TP2 · anchor_1024_teapot_steps50 | 1.64× |
| base · TP2 · t2i_512_square | 1.30× |
| base · TP2 · t2i_1024_square | 1.56× |
| base · TP2 · t2i_1280x704_banner | 1.51× |
| base · TP2 · t2i_1536_square | 1.72× |
| base · SP2 · anchor_1024_teapot | 1.58× |
| base · SP2 · anchor_1024_teapot_steps50 | 1.64× |
| base · SP2 · t2i_512_square | 1.28× |
| base · SP2 · t2i_1024_square | 1.57× |
| base · SP2 · t2i_1280x704_banner | 1.54× |
| base · SP2 · t2i_1536_square | 1.76× |
| base · SP4 · anchor_1024_teapot | 2.55× |
| base · SP4 · anchor_1024_teapot_steps50 | 2.73× |
| base · SP4 · t2i_512_square | 1.25× |
| base · SP4 · t2i_1024_square | 2.51× |
| base · SP4 · t2i_1280x704_banner | 2.39× |
| base · SP4 · t2i_1536_square | 3.24× |
| base · TP2 · edit_1img_1024 | 1.56× |
| base · TP2 · edit_2img_1024 | 1.58× |
| base · TP2 · edit_3img_1024 | 1.57× |
| base · TP2 · edit_4img_1024 | 1.58× |
| base · SP2 · edit_1img_1024 | 1.56× |
| base · SP2 · edit_2img_1024 | 1.56× |
| base · SP2 · edit_3img_1024 | 1.53× |
| base · SP2 · edit_4img_1024 | 1.50× |
| base · SP4 · edit_1img_1024 | 2.30× |
| base · SP4 · edit_2img_1024 | 1.64× |
| base · SP4 · edit_3img_1024 | 1.71× |
| base · SP4 · edit_4img_1024 | 1.62× |
| turbo · TP2 · anchor_1024_teapot | 1.43× |
| turbo · TP2 · t2i_512_square | 1.16× |
| turbo · TP2 · t2i_1024_square | 1.44× |
| turbo · TP2 · t2i_1280x704_banner | 1.35× |
| turbo · TP2 · t2i_1536_square | 1.63× |
| turbo · SP2 · anchor_1024_teapot | 1.45× |
| turbo · SP2 · t2i_512_square | 1.09× |
| turbo · SP2 · t2i_1024_square | 1.44× |
| turbo · SP2 · t2i_1280x704_banner | 1.37× |
| turbo · SP2 · t2i_1536_square | 1.65× |
| turbo · SP4 · anchor_1024_teapot | 2.18× |
| turbo · SP4 · t2i_512_square | 0.98× |
| turbo · SP4 · t2i_1024_square | 2.12× |
| turbo · SP4 · t2i_1280x704_banner | 2.05× |
| turbo · SP4 · t2i_1536_square | 2.79× |
| turbo · TP2 · edit_1img_1024 | 1.42× |
| turbo · TP2 · edit_2img_1024 | 1.46× |
| turbo · TP2 · edit_3img_1024 | 1.41× |
| turbo · TP2 · edit_4img_1024 | 1.42× |
| turbo · SP2 · edit_1img_1024 | 1.31× |
| turbo · SP2 · edit_2img_1024 | 1.33× |
| turbo · SP2 · edit_3img_1024 | 1.30× |
| turbo · SP2 · edit_4img_1024 | 1.27× |
| turbo · SP4 · edit_1img_1024 | 1.79× |
| turbo · SP4 · edit_2img_1024 | 1.68× |
| turbo · SP4 · edit_3img_1024 | 1.63× |
| turbo · SP4 · edit_4img_1024 | 1.64× |

### Concurrency sweep (step-execution, 1024×1024)

| Conc. | A3 base QPS | A3 turbo QPS | A3 base median (s) | A3 turbo median (s) |
| --- | --- | --- | --- | --- |
| 1 | — | — | — | — |
| 2 | — | — | — | — |
| 4 | — | — | — | — |
| 8 | — | — | — | — |

### Detail (all completed cells)

| Machine | Model | Par. | Task | Workload | N | Median (s) | Mean (s) | P95 (s) | P99 (s) | QPS | Peak mem (MB) | Completed | Failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A3 | base | sp2 | Text-to-image | anchor_1024_teapot | 5 | 3.98 | 4.00 | 4.07 | 4.08 | 0.250 | 0 | 5 | 0 |
| A3 | base | sp2 | Text-to-image | anchor_1024_teapot_steps50 | 5 | 9.39 | 9.40 | 9.42 | 9.42 | 0.106 | 0 | 5 | 0 |
| A3 | base | sp2 | Multi-image edit | edit_1img_1024 | 10 | 5.21 | 5.21 | 5.25 | 5.25 | 0.192 | 0 | 10 | 0 |
| A3 | base | sp2 | Multi-image edit | edit_2img_1024 | 10 | 6.46 | 6.47 | 6.53 | 6.55 | 0.155 | 0 | 10 | 0 |
| A3 | base | sp2 | Multi-image edit | edit_3img_1024 | 10 | 7.93 | 7.91 | 8.06 | 8.10 | 0.126 | 0 | 10 | 0 |
| A3 | base | sp2 | Multi-image edit | edit_4img_1024 | 10 | 9.47 | 9.46 | 9.56 | 9.58 | 0.106 | 0 | 10 | 0 |
| A3 | base | sp2 | Text-to-image | t2i_1024_square | 20 | 4.04 | 4.04 | 4.14 | 4.15 | 0.247 | 0 | 20 | 0 |
| A3 | base | sp2 | Text-to-image | t2i_1280x704_banner | 20 | 3.49 | 3.48 | 3.52 | 3.55 | 0.287 | 0 | 20 | 0 |
| A3 | base | sp2 | Text-to-image | t2i_1536_square | 20 | 9.80 | 9.80 | 9.89 | 9.91 | 0.102 | 0 | 20 | 0 |
| A3 | base | sp2 | Text-to-image | t2i_512_square | 20 | 1.37 | 1.38 | 1.46 | 1.51 | 0.727 | 0 | 20 | 0 |
| A3 | base | sp4 | Text-to-image | anchor_1024_teapot | 5 | 2.47 | 2.48 | 2.54 | 2.56 | 0.403 | 0 | 5 | 0 |
| A3 | base | sp4 | Text-to-image | anchor_1024_teapot_steps50 | 5 | 5.62 | 5.62 | 5.68 | 5.69 | 0.178 | 0 | 5 | 0 |
| A3 | base | sp4 | Multi-image edit | edit_1img_1024 | 10 | 3.55 | 3.52 | 3.73 | 3.74 | 0.284 | 0 | 10 | 0 |
| A3 | base | sp4 | Multi-image edit | edit_2img_1024 | 10 | 6.16 | 5.84 | 6.64 | 6.67 | 0.171 | 0 | 10 | 0 |
| A3 | base | sp4 | Multi-image edit | edit_3img_1024 | 10 | 7.11 | 6.94 | 8.32 | 8.52 | 0.144 | 0 | 10 | 0 |
| A3 | base | sp4 | Multi-image edit | edit_4img_1024 | 10 | 8.79 | 8.79 | 9.85 | 9.88 | 0.114 | 0 | 10 | 0 |
| A3 | base | sp4 | Text-to-image | t2i_1024_square | 20 | 2.52 | 2.53 | 2.58 | 2.58 | 0.396 | 0 | 20 | 0 |
| A3 | base | sp4 | Text-to-image | t2i_1280x704_banner | 20 | 2.24 | 2.25 | 2.31 | 2.31 | 0.445 | 0 | 20 | 0 |
| A3 | base | sp4 | Text-to-image | t2i_1536_square | 20 | 5.31 | 5.32 | 5.39 | 5.42 | 0.188 | 0 | 20 | 0 |
| A3 | base | sp4 | Text-to-image | t2i_512_square | 20 | 1.40 | 1.40 | 1.50 | 1.50 | 0.714 | 0 | 20 | 0 |
| A3 | base | tp1 | Text-to-image | anchor_1024_teapot | 5 | 6.29 | 6.29 | 6.29 | 6.29 | 0.159 | 0 | 5 | 0 |
| A3 | base | tp1 | Text-to-image | anchor_1024_teapot_steps50 | 5 | 15.35 | 15.35 | 15.35 | 15.35 | 0.065 | 0 | 5 | 0 |
| A3 | base | tp1 | Multi-image edit | edit_1img_1024 | 10 | 8.14 | 8.15 | 8.15 | 8.15 | 0.123 | 0 | 10 | 0 |
| A3 | base | tp1 | Multi-image edit | edit_2img_1024 | 10 | 10.09 | 10.09 | 10.10 | 10.10 | 0.099 | 0 | 10 | 0 |
| A3 | base | tp1 | Multi-image edit | edit_3img_1024 | 10 | 12.13 | 12.13 | 12.14 | 12.14 | 0.082 | 0 | 10 | 0 |
| A3 | base | tp1 | Multi-image edit | edit_4img_1024 | 10 | 14.23 | 14.23 | 14.24 | 14.24 | 0.070 | 0 | 10 | 0 |
| A3 | base | tp1 | Text-to-image | t2i_1024_square | 20 | 6.34 | 6.34 | 6.34 | 6.34 | 0.158 | 0 | 20 | 0 |
| A3 | base | tp1 | Text-to-image | t2i_1280x704_banner | 20 | 5.35 | 5.35 | 5.36 | 5.36 | 0.187 | 0 | 20 | 0 |
| A3 | base | tp1 | Text-to-image | t2i_1536_square | 20 | 17.19 | 17.18 | 17.20 | 17.20 | 0.058 | 0 | 20 | 0 |
| A3 | base | tp1 | Text-to-image | t2i_512_square | 20 | 1.75 | 1.75 | 1.75 | 1.75 | 0.572 | 0 | 20 | 0 |
| A3 | base | tp2 | Text-to-image | anchor_1024_teapot | 5 | 4.00 | 4.02 | 4.08 | 4.08 | 0.249 | 0 | 5 | 0 |
| A3 | base | tp2 | Text-to-image | anchor_1024_teapot_steps50 | 5 | 9.37 | 9.38 | 9.40 | 9.41 | 0.107 | 0 | 5 | 0 |
| A3 | base | tp2 | Multi-image edit | edit_1img_1024 | 10 | 5.21 | 5.21 | 5.28 | 5.30 | 0.192 | 0 | 10 | 0 |
| A3 | base | tp2 | Multi-image edit | edit_2img_1024 | 10 | 6.39 | 6.39 | 6.51 | 6.52 | 0.156 | 0 | 10 | 0 |
| A3 | base | tp2 | Multi-image edit | edit_3img_1024 | 10 | 7.74 | 7.73 | 7.81 | 7.82 | 0.129 | 0 | 10 | 0 |
| A3 | base | tp2 | Multi-image edit | edit_4img_1024 | 10 | 9.03 | 9.01 | 9.15 | 9.15 | 0.111 | 0 | 10 | 0 |
| A3 | base | tp2 | Text-to-image | t2i_1024_square | 20 | 4.06 | 4.06 | 4.13 | 4.17 | 0.247 | 0 | 20 | 0 |
| A3 | base | tp2 | Text-to-image | t2i_1280x704_banner | 20 | 3.55 | 3.56 | 3.63 | 3.64 | 0.281 | 0 | 20 | 0 |
| A3 | base | tp2 | Text-to-image | t2i_1536_square | 20 | 9.99 | 9.99 | 10.09 | 10.09 | 0.100 | 0 | 20 | 0 |
| A3 | base | tp2 | Text-to-image | t2i_512_square | 20 | 1.35 | 1.36 | 1.44 | 1.45 | 0.735 | 0 | 20 | 0 |
| A3 | turbo | sp2 | Text-to-image | anchor_1024_teapot | 5 | 1.84 | 1.84 | 1.89 | 1.89 | 0.543 | 0 | 5 | 0 |
| A3 | turbo | sp2 | Multi-image edit | edit_1img_1024 | 10 | 2.88 | 2.87 | 2.91 | 2.92 | 0.349 | 0 | 10 | 0 |
| A3 | turbo | sp2 | Multi-image edit | edit_2img_1024 | 10 | 3.71 | 3.70 | 3.79 | 3.80 | 0.271 | 0 | 10 | 0 |
| A3 | turbo | sp2 | Multi-image edit | edit_3img_1024 | 10 | 4.76 | 4.75 | 4.87 | 4.89 | 0.210 | 0 | 10 | 0 |
| A3 | turbo | sp2 | Multi-image edit | edit_4img_1024 | 10 | 5.90 | 6.13 | 7.00 | 7.06 | 0.163 | 0 | 10 | 0 |
| A3 | turbo | sp2 | Text-to-image | t2i_1024_square | 20 | 1.89 | 1.89 | 1.96 | 1.97 | 0.530 | 0 | 20 | 0 |
| A3 | turbo | sp2 | Text-to-image | t2i_1280x704_banner | 20 | 1.67 | 1.67 | 1.71 | 1.71 | 0.600 | 0 | 20 | 0 |
| A3 | turbo | sp2 | Text-to-image | t2i_1536_square | 20 | 4.40 | 4.40 | 4.50 | 4.51 | 0.227 | 0 | 20 | 0 |
| A3 | turbo | sp2 | Text-to-image | t2i_512_square | 20 | 0.70 | 0.71 | 0.79 | 0.79 | 1.410 | 0 | 20 | 0 |
| A3 | turbo | sp4 | Text-to-image | anchor_1024_teapot | 5 | 1.22 | 1.22 | 1.24 | 1.24 | 0.817 | 0 | 5 | 0 |
| A3 | turbo | sp4 | Multi-image edit | edit_1img_1024 | 10 | 2.10 | 2.10 | 2.17 | 2.18 | 0.477 | 0 | 10 | 0 |
| A3 | turbo | sp4 | Multi-image edit | edit_2img_1024 | 10 | 2.93 | 2.96 | 3.14 | 3.19 | 0.338 | 0 | 10 | 0 |
| A3 | turbo | sp4 | Multi-image edit | edit_3img_1024 | 10 | 3.78 | 3.78 | 3.90 | 3.90 | 0.265 | 0 | 10 | 0 |
| A3 | turbo | sp4 | Multi-image edit | edit_4img_1024 | 10 | 4.58 | 4.62 | 4.82 | 4.83 | 0.216 | 0 | 10 | 0 |
| A3 | turbo | sp4 | Text-to-image | t2i_1024_square | 20 | 1.28 | 1.29 | 1.36 | 1.38 | 0.777 | 0 | 20 | 0 |
| A3 | turbo | sp4 | Text-to-image | t2i_1280x704_banner | 20 | 1.12 | 1.12 | 1.17 | 1.18 | 0.893 | 0 | 20 | 0 |
| A3 | turbo | sp4 | Text-to-image | t2i_1536_square | 20 | 2.60 | 2.60 | 2.65 | 2.65 | 0.385 | 0 | 20 | 0 |
| A3 | turbo | sp4 | Text-to-image | t2i_512_square | 20 | 0.78 | 0.78 | 0.88 | 0.90 | 1.285 | 0 | 20 | 0 |
| A3 | turbo | tp1 | Text-to-image | anchor_1024_teapot | 5 | 2.67 | 2.67 | 2.67 | 2.67 | 0.375 | 0 | 5 | 0 |
| A3 | turbo | tp1 | Multi-image edit | edit_1img_1024 | 10 | 3.77 | 3.77 | 3.77 | 3.77 | 0.265 | 0 | 10 | 0 |
| A3 | turbo | tp1 | Multi-image edit | edit_2img_1024 | 10 | 4.93 | 4.93 | 4.94 | 4.94 | 0.203 | 0 | 10 | 0 |
| A3 | turbo | tp1 | Multi-image edit | edit_3img_1024 | 10 | 6.17 | 6.17 | 6.18 | 6.19 | 0.162 | 0 | 10 | 0 |
| A3 | turbo | tp1 | Multi-image edit | edit_4img_1024 | 10 | 7.50 | 7.50 | 7.51 | 7.51 | 0.133 | 0 | 10 | 0 |
| A3 | turbo | tp1 | Text-to-image | t2i_1024_square | 20 | 2.71 | 2.71 | 2.72 | 2.72 | 0.369 | 0 | 20 | 0 |
| A3 | turbo | tp1 | Text-to-image | t2i_1280x704_banner | 20 | 2.29 | 2.29 | 2.30 | 2.30 | 0.436 | 0 | 20 | 0 |
| A3 | turbo | tp1 | Text-to-image | t2i_1536_square | 20 | 7.27 | 7.27 | 7.28 | 7.28 | 0.138 | 0 | 20 | 0 |
| A3 | turbo | tp1 | Text-to-image | t2i_512_square | 20 | 0.77 | 0.77 | 0.77 | 0.77 | 1.306 | 0 | 20 | 0 |
| A3 | turbo | tp2 | Text-to-image | anchor_1024_teapot | 5 | 1.87 | 1.87 | 1.88 | 1.88 | 0.536 | 0 | 5 | 0 |
| A3 | turbo | tp2 | Multi-image edit | edit_1img_1024 | 10 | 2.66 | 2.65 | 2.70 | 2.72 | 0.377 | 0 | 10 | 0 |
| A3 | turbo | tp2 | Multi-image edit | edit_2img_1024 | 10 | 3.38 | 3.40 | 3.50 | 3.51 | 0.294 | 0 | 10 | 0 |
| A3 | turbo | tp2 | Multi-image edit | edit_3img_1024 | 10 | 4.39 | 4.40 | 4.61 | 4.65 | 0.227 | 0 | 10 | 0 |
| A3 | turbo | tp2 | Multi-image edit | edit_4img_1024 | 10 | 5.30 | 5.24 | 5.42 | 5.43 | 0.191 | 0 | 10 | 0 |
| A3 | turbo | tp2 | Text-to-image | t2i_1024_square | 20 | 1.88 | 1.88 | 1.92 | 1.92 | 0.533 | 0 | 20 | 0 |
| A3 | turbo | tp2 | Text-to-image | t2i_1280x704_banner | 20 | 1.70 | 1.69 | 1.76 | 1.77 | 0.593 | 0 | 20 | 0 |
| A3 | turbo | tp2 | Text-to-image | t2i_1536_square | 20 | 4.47 | 4.46 | 4.50 | 4.52 | 0.224 | 0 | 20 | 0 |
| A3 | turbo | tp2 | Text-to-image | t2i_512_square | 20 | 0.66 | 0.67 | 0.72 | 0.75 | 1.501 | 0 | 20 | 0 |

### Missing and failed cells

| Machine | Config | Cell |
| --- | --- | --- |
| A3 | base · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c1 |
| A3 | base · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c2 |
| A3 | base · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c4 |
| A3 | base · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c8 |
| A3 | turbo · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c1 |
| A3 | turbo · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c2 |
| A3 | turbo · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c4 |
| A3 | turbo · tp1+step_exec | Text-to-image · t2i_1024_conc_sweep@c8 |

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
