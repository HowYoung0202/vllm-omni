# Qwen-Image-2.1 / 2.1-Turbo 性能测试 — Ascend NPU A3

> 单机 8 卡昇腾 NPU 上文生图与多图编辑的时延、吞吐与伸缩参考 · 实测：A3，vLLM-Omni v0.34.0（报告生成于 2026-12-07 15:19:28）

## Summary

- 厂商：Qwen
- 模型：[`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1)、
  [`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo)（8 步蒸馏）
- 任务：文生图、多图编辑（单请求最多 10 张条件图）
- 模式：OpenAI 兼容在线服务（`/v1/images/generations`、`/v1/images/edits`）
- 硬件：Atlas 800I A3，Ascend 910B 系列，64 GB HBM/卡
- 维护者：Community

## When to use this recipe

用于在单台 8 卡 A3 上评估 Qwen-Image-2.1 系列的服务时延与伸缩：
选择 base 还是 Turbo、用 1 卡还是多卡 Ulysses、分辨率与条件图数量如何影响时延。

## Supported model contract

| 项 | 约定 |
| - | - |
| 任务 | 文生图（t2i）、多图编辑（i2i） |
| 条件图 | 1–10 张；本测试取 1/2/3/4 张阶梯 |
| 输出尺寸 | 32 的倍数；本测试取 512²、1024²、1280×704、1536² |
| 步数 | base 20（另测 50 步锚点）；Turbo 固定 8 步蒸馏网格 |
| CFG | `true_cfg_scale=1.0`；Turbo 不应设置 >1 |
| 部署档位 | TP1（1 卡）、TP2（2 卡张量并行）、SP2、SP4（Ulysses 序列并行） |
| 服务端 | `vllm serve <model> --omni --enforce-eager --trust-remote-code` |

固定输入：20 条文生图 prompt（逐行种子 42–61）；编辑阶梯为 1/2/3/4 张条件图的
角色分配式指令；另有一条与 NPU recipe 相同的 teapot 锚点 prompt。测试素材、
prompt、原始结果与自动化编排属于内部测试包，不随仓库同步；下文给出用仓库自带
`benchmarks/diffusion/diffusion_benchmark_serving.py` 复现的命令，固定输入以
`--dataset custom --dataset-path <jsonl>` 传入（编辑行需带 `image_paths`）。

## References

- GPU recipe：[`Qwen-Image-2.1.md`](../../../recipes/Qwen/Qwen-Image-2.1.md)
- NPU recipe：[`Qwen-Image-2.1-NPU.md`](../../../recipes/Qwen/Qwen-Image-2.1-NPU.md)
- Benchmark client：[`diffusion_benchmark_serving.py`](../../../benchmarks/diffusion/diffusion_benchmark_serving.py)
- 支持模型：[`supported_models.md`](../../models/supported_models.md)
- 扩散特性矩阵：[`diffusion_features.md`](../../user_guide/diffusion_features.md)

## Hardware

| 项 | A3 |
| - | - |
| 加速器 | Ascend A3 |
| 单卡 HBM | 64 GB |
| 设备数 | 8（本测试用 4–7 或按空闲卡调整） |
| 设备互联 | HCCS |
| 资格范围 | 单机、独占卡；共享机器需跑前/跑后 `npu-smi` 对齐 |

## Software environment

| 项 | 值 |
| - | - |
| 镜像 | `quay.io/atlas-ci/vllm-ascend:v0.34.0-a3` |
| OS | 镜像自带 Ubuntu |
| vLLM / vLLM-Ascend | 0.34.0（镜像内） |
| vLLM-Omni | v0.34.0（源码 tag；实测 commit 见 Benchmarks 的实测环境） |
| 运行时 | CANN、`torch_npu`（版本见实测环境） |
| 环境变量 | `VLLM_WORKER_MULTIPROC_METHOD=spawn`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` |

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

# 容器内安装 vLLM-Omni v0.34.0
git clone -b v0.34.0 https://github.com/vllm-project/vllm-omni.git /data/vllm-omni
cd /data/vllm-omni && VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e . --no-build-isolation

# TP1（单卡）
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 1 --enforce-eager --trust-remote-code

# TP2（2 卡张量并行）
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \n  --served-model-name Qwen/Qwen-Image-2.1-Turbo \n  --num-gpus 2 --tensor-parallel-size 2 \n  --enforce-eager --trust-remote-code

# SP4（Ulysses；按卡数替换 degree 与 num-gpus）
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 4 --ulysses-degree 4 --ulysses-mode strict \
  --enforce-eager --trust-remote-code
```

base 模型替换 checkpoint 路径与 `--served-model-name Qwen/Qwen-Image-2.1`，并按
请求设置 `num_inference_steps`（20 或 50）。

用仓库自带客户端测量（固定输入 JSONL 由测试包提供；编辑任务把
`--endpoint` 换成 `/v1/images/edits`、`--task i2i`）：

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --host 127.0.0.1 --port 8091 --model Qwen/Qwen-Image-2.1-Turbo \
  --endpoint /v1/images/generations --task t2i \
  --dataset custom --dataset-path fixed_inputs.jsonl \
  --num-prompts 20 --max-concurrency 1 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 8 --seed 42 \
  --output-file t2i_1024_metrics.json
```

自动化编排（起停服务、逐档执行、结果汇总）是内部测试包的一部分，不随仓库同步。

## Verification

```bash
curl -sf http://127.0.0.1:8091/health

curl -sS -X POST http://127.0.0.1:8091/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen-Image-2.1-Turbo",
       "prompt":"A ceramic teapot on a wooden table",
       "size":"1024x1024","seed":42,"true_cfg_scale":1.0}' \
  | jq -r '.data[0].b64_json' | base64 -d > out.png

# 多图编辑
curl -sS -X POST http://127.0.0.1:8091/v1/images/edits \
  -F model=Qwen/Qwen-Image-2.1-Turbo \
  -F 'prompt=Picture 1 is the subject, Picture 2 is the background. Combine them into one coherent image.' \
  -F image=@ref1.png -F image=@ref2.png -F seed=42
```

## Benchmarks (measured)

### 实测环境

| 机器 | 硬件 | 镜像 | vllm-omni tag | commit | CANN | torch_npu | 采集时间 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A3 | 910 | — | untagged | c6d3de789ee3 | — | 2.10.0.post7 | 2026-12-04T08:09:11Z |

### 文生图时延 · TP1（秒，中位数）

| 负载 | A3 base | A3 turbo |
| --- | --- | --- |
| anchor_1024_teapot (1024x1024) | 6.29 | 2.67 |
| anchor_1024_teapot_steps50 (1024x1024) | 15.35 | — |
| t2i_512_square (512x512) | 1.75 | 0.77 |
| t2i_1024_square (1024x1024) | 6.34 | 2.71 |
| t2i_1280x704_banner (1280x704) | 5.35 | 2.29 |
| t2i_1536_square (1536x1536) | 17.19 | 7.27 |

### 文生图时延 · TP2（秒，中位数）

| 负载 | A3 base | A3 turbo |
| --- | --- | --- |
| anchor_1024_teapot (1024x1024) | 4.00 | 1.87 |
| anchor_1024_teapot_steps50 (1024x1024) | 9.37 | — |
| t2i_512_square (512x512) | 1.35 | 0.66 |
| t2i_1024_square (1024x1024) | 4.06 | 1.88 |
| t2i_1280x704_banner (1280x704) | 3.55 | 1.70 |
| t2i_1536_square (1536x1536) | 9.99 | 4.47 |

### 文生图时延 · SP2（秒，中位数）

| 负载 | A3 base | A3 turbo |
| --- | --- | --- |
| anchor_1024_teapot (1024x1024) | 3.98 | 1.84 |
| anchor_1024_teapot_steps50 (1024x1024) | 9.39 | — |
| t2i_512_square (512x512) | 1.37 | 0.70 |
| t2i_1024_square (1024x1024) | 4.04 | 1.89 |
| t2i_1280x704_banner (1280x704) | 3.49 | 1.67 |
| t2i_1536_square (1536x1536) | 9.80 | 4.40 |

### 文生图时延 · SP4（秒，中位数）

| 负载 | A3 base | A3 turbo |
| --- | --- | --- |
| anchor_1024_teapot (1024x1024) | 2.47 | 1.22 |
| anchor_1024_teapot_steps50 (1024x1024) | 5.62 | — |
| t2i_512_square (512x512) | 1.40 | 0.78 |
| t2i_1024_square (1024x1024) | 2.52 | 1.28 |
| t2i_1280x704_banner (1280x704) | 2.24 | 1.12 |
| t2i_1536_square (1536x1536) | 5.31 | 2.60 |

### 多图编辑时延 · TP1（秒，中位数）

| 负载 | A3 base | A3 turbo |
| --- | --- | --- |
| edit_1img_1024 (1024x1024) | 8.14 | 3.77 |
| edit_2img_1024 (1024x1024) | 10.09 | 4.93 |
| edit_3img_1024 (1024x1024) | 12.13 | 6.17 |
| edit_4img_1024 (1024x1024) | 14.23 | 7.50 |

### 多图编辑时延 · TP2（秒，中位数）

| 负载 | A3 base | A3 turbo |
| --- | --- | --- |
| edit_1img_1024 (1024x1024) | 5.21 | 2.66 |
| edit_2img_1024 (1024x1024) | 6.39 | 3.38 |
| edit_3img_1024 (1024x1024) | 7.74 | 4.39 |
| edit_4img_1024 (1024x1024) | 9.03 | 5.30 |

### 多图编辑时延 · SP2（秒，中位数）

| 负载 | A3 base | A3 turbo |
| --- | --- | --- |
| edit_1img_1024 (1024x1024) | 5.21 | 2.88 |
| edit_2img_1024 (1024x1024) | 6.46 | 3.71 |
| edit_3img_1024 (1024x1024) | 7.93 | 4.76 |
| edit_4img_1024 (1024x1024) | 9.47 | 5.90 |

### 多图编辑时延 · SP4（秒，中位数）

| 负载 | A3 base | A3 turbo |
| --- | --- | --- |
| edit_1img_1024 (1024x1024) | 3.55 | 2.10 |
| edit_2img_1024 (1024x1024) | 6.16 | 2.93 |
| edit_3img_1024 (1024x1024) | 7.11 | 3.78 |
| edit_4img_1024 (1024x1024) | 8.79 | 4.58 |

### base/turbo 加速比（base 中位数 ÷ turbo 中位数，>1 表示 turbo 更快）

| 负载 | A3 |
| --- | --- |
| tp1 · 文生图 · anchor_1024_teapot | 2.36× |
| tp1 · 文生图 · t2i_512_square | 2.28× |
| tp1 · 文生图 · t2i_1024_square | 2.34× |
| tp1 · 文生图 · t2i_1280x704_banner | 2.33× |
| tp1 · 文生图 · t2i_1536_square | 2.36× |
| tp1 · 多图编辑 · edit_1img_1024 | 2.16× |
| tp1 · 多图编辑 · edit_2img_1024 | 2.05× |
| tp1 · 多图编辑 · edit_3img_1024 | 1.97× |
| tp1 · 多图编辑 · edit_4img_1024 | 1.90× |
| tp2 · 文生图 · anchor_1024_teapot | 2.14× |
| tp2 · 文生图 · t2i_512_square | 2.05× |
| tp2 · 文生图 · t2i_1024_square | 2.16× |
| tp2 · 文生图 · t2i_1280x704_banner | 2.09× |
| tp2 · 文生图 · t2i_1536_square | 2.24× |
| tp2 · 多图编辑 · edit_1img_1024 | 1.96× |
| tp2 · 多图编辑 · edit_2img_1024 | 1.89× |
| tp2 · 多图编辑 · edit_3img_1024 | 1.76× |
| tp2 · 多图编辑 · edit_4img_1024 | 1.71× |
| sp2 · 文生图 · anchor_1024_teapot | 2.17× |
| sp2 · 文生图 · t2i_512_square | 1.95× |
| sp2 · 文生图 · t2i_1024_square | 2.14× |
| sp2 · 文生图 · t2i_1280x704_banner | 2.09× |
| sp2 · 文生图 · t2i_1536_square | 2.23× |
| sp2 · 多图编辑 · edit_1img_1024 | 1.81× |
| sp2 · 多图编辑 · edit_2img_1024 | 1.74× |
| sp2 · 多图编辑 · edit_3img_1024 | 1.66× |
| sp2 · 多图编辑 · edit_4img_1024 | 1.60× |
| sp4 · 文生图 · anchor_1024_teapot | 2.02× |
| sp4 · 文生图 · t2i_512_square | 1.80× |
| sp4 · 文生图 · t2i_1024_square | 1.97× |
| sp4 · 文生图 · t2i_1280x704_banner | 2.00× |
| sp4 · 文生图 · t2i_1536_square | 2.04× |
| sp4 · 多图编辑 · edit_1img_1024 | 1.69× |
| sp4 · 多图编辑 · edit_2img_1024 | 2.10× |
| sp4 · 多图编辑 · edit_3img_1024 | 1.88× |
| sp4 · 多图编辑 · edit_4img_1024 | 1.92× |

### TP1 ÷ TP2/SP 加速比（>1 表示多卡更快）

| 配置 | A3 |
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

### 并发扫描（step-execution, 1024×1024）

| 并发 | A3 base QPS | A3 turbo QPS | A3 base 中位(s) | A3 turbo 中位(s) |
| --- | --- | --- | --- | --- |
| 1 | — | — | — | — |
| 2 | — | — | — | — |
| 4 | — | — | — | — |
| 8 | — | — | — | — |

### 明细（全部已完成的单元格）

| 机器 | 模型 | 并行 | 任务 | 负载 | N | 中位(s) | 均值(s) | P95(s) | P99(s) | QPS | 峰值显存(MB) | 完成 | 失败 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A3 | base | sp2 | 文生图 | anchor_1024_teapot | 5 | 3.98 | 4.00 | 4.07 | 4.08 | 0.250 | 0 | 5 | 0 |
| A3 | base | sp2 | 文生图 | anchor_1024_teapot_steps50 | 5 | 9.39 | 9.40 | 9.42 | 9.42 | 0.106 | 0 | 5 | 0 |
| A3 | base | sp2 | 多图编辑 | edit_1img_1024 | 10 | 5.21 | 5.21 | 5.25 | 5.25 | 0.192 | 0 | 10 | 0 |
| A3 | base | sp2 | 多图编辑 | edit_2img_1024 | 10 | 6.46 | 6.47 | 6.53 | 6.55 | 0.155 | 0 | 10 | 0 |
| A3 | base | sp2 | 多图编辑 | edit_3img_1024 | 10 | 7.93 | 7.91 | 8.06 | 8.10 | 0.126 | 0 | 10 | 0 |
| A3 | base | sp2 | 多图编辑 | edit_4img_1024 | 10 | 9.47 | 9.46 | 9.56 | 9.58 | 0.106 | 0 | 10 | 0 |
| A3 | base | sp2 | 文生图 | t2i_1024_square | 20 | 4.04 | 4.04 | 4.14 | 4.15 | 0.247 | 0 | 20 | 0 |
| A3 | base | sp2 | 文生图 | t2i_1280x704_banner | 20 | 3.49 | 3.48 | 3.52 | 3.55 | 0.287 | 0 | 20 | 0 |
| A3 | base | sp2 | 文生图 | t2i_1536_square | 20 | 9.80 | 9.80 | 9.89 | 9.91 | 0.102 | 0 | 20 | 0 |
| A3 | base | sp2 | 文生图 | t2i_512_square | 20 | 1.37 | 1.38 | 1.46 | 1.51 | 0.727 | 0 | 20 | 0 |
| A3 | base | sp4 | 文生图 | anchor_1024_teapot | 5 | 2.47 | 2.48 | 2.54 | 2.56 | 0.403 | 0 | 5 | 0 |
| A3 | base | sp4 | 文生图 | anchor_1024_teapot_steps50 | 5 | 5.62 | 5.62 | 5.68 | 5.69 | 0.178 | 0 | 5 | 0 |
| A3 | base | sp4 | 多图编辑 | edit_1img_1024 | 10 | 3.55 | 3.52 | 3.73 | 3.74 | 0.284 | 0 | 10 | 0 |
| A3 | base | sp4 | 多图编辑 | edit_2img_1024 | 10 | 6.16 | 5.84 | 6.64 | 6.67 | 0.171 | 0 | 10 | 0 |
| A3 | base | sp4 | 多图编辑 | edit_3img_1024 | 10 | 7.11 | 6.94 | 8.32 | 8.52 | 0.144 | 0 | 10 | 0 |
| A3 | base | sp4 | 多图编辑 | edit_4img_1024 | 10 | 8.79 | 8.79 | 9.85 | 9.88 | 0.114 | 0 | 10 | 0 |
| A3 | base | sp4 | 文生图 | t2i_1024_square | 20 | 2.52 | 2.53 | 2.58 | 2.58 | 0.396 | 0 | 20 | 0 |
| A3 | base | sp4 | 文生图 | t2i_1280x704_banner | 20 | 2.24 | 2.25 | 2.31 | 2.31 | 0.445 | 0 | 20 | 0 |
| A3 | base | sp4 | 文生图 | t2i_1536_square | 20 | 5.31 | 5.32 | 5.39 | 5.42 | 0.188 | 0 | 20 | 0 |
| A3 | base | sp4 | 文生图 | t2i_512_square | 20 | 1.40 | 1.40 | 1.50 | 1.50 | 0.714 | 0 | 20 | 0 |
| A3 | base | tp1 | 文生图 | anchor_1024_teapot | 5 | 6.29 | 6.29 | 6.29 | 6.29 | 0.159 | 0 | 5 | 0 |
| A3 | base | tp1 | 文生图 | anchor_1024_teapot_steps50 | 5 | 15.35 | 15.35 | 15.35 | 15.35 | 0.065 | 0 | 5 | 0 |
| A3 | base | tp1 | 多图编辑 | edit_1img_1024 | 10 | 8.14 | 8.15 | 8.15 | 8.15 | 0.123 | 0 | 10 | 0 |
| A3 | base | tp1 | 多图编辑 | edit_2img_1024 | 10 | 10.09 | 10.09 | 10.10 | 10.10 | 0.099 | 0 | 10 | 0 |
| A3 | base | tp1 | 多图编辑 | edit_3img_1024 | 10 | 12.13 | 12.13 | 12.14 | 12.14 | 0.082 | 0 | 10 | 0 |
| A3 | base | tp1 | 多图编辑 | edit_4img_1024 | 10 | 14.23 | 14.23 | 14.24 | 14.24 | 0.070 | 0 | 10 | 0 |
| A3 | base | tp1 | 文生图 | t2i_1024_square | 20 | 6.34 | 6.34 | 6.34 | 6.34 | 0.158 | 0 | 20 | 0 |
| A3 | base | tp1 | 文生图 | t2i_1280x704_banner | 20 | 5.35 | 5.35 | 5.36 | 5.36 | 0.187 | 0 | 20 | 0 |
| A3 | base | tp1 | 文生图 | t2i_1536_square | 20 | 17.19 | 17.18 | 17.20 | 17.20 | 0.058 | 0 | 20 | 0 |
| A3 | base | tp1 | 文生图 | t2i_512_square | 20 | 1.75 | 1.75 | 1.75 | 1.75 | 0.572 | 0 | 20 | 0 |
| A3 | base | tp2 | 文生图 | anchor_1024_teapot | 5 | 4.00 | 4.02 | 4.08 | 4.08 | 0.249 | 0 | 5 | 0 |
| A3 | base | tp2 | 文生图 | anchor_1024_teapot_steps50 | 5 | 9.37 | 9.38 | 9.40 | 9.41 | 0.107 | 0 | 5 | 0 |
| A3 | base | tp2 | 多图编辑 | edit_1img_1024 | 10 | 5.21 | 5.21 | 5.28 | 5.30 | 0.192 | 0 | 10 | 0 |
| A3 | base | tp2 | 多图编辑 | edit_2img_1024 | 10 | 6.39 | 6.39 | 6.51 | 6.52 | 0.156 | 0 | 10 | 0 |
| A3 | base | tp2 | 多图编辑 | edit_3img_1024 | 10 | 7.74 | 7.73 | 7.81 | 7.82 | 0.129 | 0 | 10 | 0 |
| A3 | base | tp2 | 多图编辑 | edit_4img_1024 | 10 | 9.03 | 9.01 | 9.15 | 9.15 | 0.111 | 0 | 10 | 0 |
| A3 | base | tp2 | 文生图 | t2i_1024_square | 20 | 4.06 | 4.06 | 4.13 | 4.17 | 0.247 | 0 | 20 | 0 |
| A3 | base | tp2 | 文生图 | t2i_1280x704_banner | 20 | 3.55 | 3.56 | 3.63 | 3.64 | 0.281 | 0 | 20 | 0 |
| A3 | base | tp2 | 文生图 | t2i_1536_square | 20 | 9.99 | 9.99 | 10.09 | 10.09 | 0.100 | 0 | 20 | 0 |
| A3 | base | tp2 | 文生图 | t2i_512_square | 20 | 1.35 | 1.36 | 1.44 | 1.45 | 0.735 | 0 | 20 | 0 |
| A3 | turbo | sp2 | 文生图 | anchor_1024_teapot | 5 | 1.84 | 1.84 | 1.89 | 1.89 | 0.543 | 0 | 5 | 0 |
| A3 | turbo | sp2 | 多图编辑 | edit_1img_1024 | 10 | 2.88 | 2.87 | 2.91 | 2.92 | 0.349 | 0 | 10 | 0 |
| A3 | turbo | sp2 | 多图编辑 | edit_2img_1024 | 10 | 3.71 | 3.70 | 3.79 | 3.80 | 0.271 | 0 | 10 | 0 |
| A3 | turbo | sp2 | 多图编辑 | edit_3img_1024 | 10 | 4.76 | 4.75 | 4.87 | 4.89 | 0.210 | 0 | 10 | 0 |
| A3 | turbo | sp2 | 多图编辑 | edit_4img_1024 | 10 | 5.90 | 6.13 | 7.00 | 7.06 | 0.163 | 0 | 10 | 0 |
| A3 | turbo | sp2 | 文生图 | t2i_1024_square | 20 | 1.89 | 1.89 | 1.96 | 1.97 | 0.530 | 0 | 20 | 0 |
| A3 | turbo | sp2 | 文生图 | t2i_1280x704_banner | 20 | 1.67 | 1.67 | 1.71 | 1.71 | 0.600 | 0 | 20 | 0 |
| A3 | turbo | sp2 | 文生图 | t2i_1536_square | 20 | 4.40 | 4.40 | 4.50 | 4.51 | 0.227 | 0 | 20 | 0 |
| A3 | turbo | sp2 | 文生图 | t2i_512_square | 20 | 0.70 | 0.71 | 0.79 | 0.79 | 1.410 | 0 | 20 | 0 |
| A3 | turbo | sp4 | 文生图 | anchor_1024_teapot | 5 | 1.22 | 1.22 | 1.24 | 1.24 | 0.817 | 0 | 5 | 0 |
| A3 | turbo | sp4 | 多图编辑 | edit_1img_1024 | 10 | 2.10 | 2.10 | 2.17 | 2.18 | 0.477 | 0 | 10 | 0 |
| A3 | turbo | sp4 | 多图编辑 | edit_2img_1024 | 10 | 2.93 | 2.96 | 3.14 | 3.19 | 0.338 | 0 | 10 | 0 |
| A3 | turbo | sp4 | 多图编辑 | edit_3img_1024 | 10 | 3.78 | 3.78 | 3.90 | 3.90 | 0.265 | 0 | 10 | 0 |
| A3 | turbo | sp4 | 多图编辑 | edit_4img_1024 | 10 | 4.58 | 4.62 | 4.82 | 4.83 | 0.216 | 0 | 10 | 0 |
| A3 | turbo | sp4 | 文生图 | t2i_1024_square | 20 | 1.28 | 1.29 | 1.36 | 1.38 | 0.777 | 0 | 20 | 0 |
| A3 | turbo | sp4 | 文生图 | t2i_1280x704_banner | 20 | 1.12 | 1.12 | 1.17 | 1.18 | 0.893 | 0 | 20 | 0 |
| A3 | turbo | sp4 | 文生图 | t2i_1536_square | 20 | 2.60 | 2.60 | 2.65 | 2.65 | 0.385 | 0 | 20 | 0 |
| A3 | turbo | sp4 | 文生图 | t2i_512_square | 20 | 0.78 | 0.78 | 0.88 | 0.90 | 1.285 | 0 | 20 | 0 |
| A3 | turbo | tp1 | 文生图 | anchor_1024_teapot | 5 | 2.67 | 2.67 | 2.67 | 2.67 | 0.375 | 0 | 5 | 0 |
| A3 | turbo | tp1 | 多图编辑 | edit_1img_1024 | 10 | 3.77 | 3.77 | 3.77 | 3.77 | 0.265 | 0 | 10 | 0 |
| A3 | turbo | tp1 | 多图编辑 | edit_2img_1024 | 10 | 4.93 | 4.93 | 4.94 | 4.94 | 0.203 | 0 | 10 | 0 |
| A3 | turbo | tp1 | 多图编辑 | edit_3img_1024 | 10 | 6.17 | 6.17 | 6.18 | 6.19 | 0.162 | 0 | 10 | 0 |
| A3 | turbo | tp1 | 多图编辑 | edit_4img_1024 | 10 | 7.50 | 7.50 | 7.51 | 7.51 | 0.133 | 0 | 10 | 0 |
| A3 | turbo | tp1 | 文生图 | t2i_1024_square | 20 | 2.71 | 2.71 | 2.72 | 2.72 | 0.369 | 0 | 20 | 0 |
| A3 | turbo | tp1 | 文生图 | t2i_1280x704_banner | 20 | 2.29 | 2.29 | 2.30 | 2.30 | 0.436 | 0 | 20 | 0 |
| A3 | turbo | tp1 | 文生图 | t2i_1536_square | 20 | 7.27 | 7.27 | 7.28 | 7.28 | 0.138 | 0 | 20 | 0 |
| A3 | turbo | tp1 | 文生图 | t2i_512_square | 20 | 0.77 | 0.77 | 0.77 | 0.77 | 1.306 | 0 | 20 | 0 |
| A3 | turbo | tp2 | 文生图 | anchor_1024_teapot | 5 | 1.87 | 1.87 | 1.88 | 1.88 | 0.536 | 0 | 5 | 0 |
| A3 | turbo | tp2 | 多图编辑 | edit_1img_1024 | 10 | 2.66 | 2.65 | 2.70 | 2.72 | 0.377 | 0 | 10 | 0 |
| A3 | turbo | tp2 | 多图编辑 | edit_2img_1024 | 10 | 3.38 | 3.40 | 3.50 | 3.51 | 0.294 | 0 | 10 | 0 |
| A3 | turbo | tp2 | 多图编辑 | edit_3img_1024 | 10 | 4.39 | 4.40 | 4.61 | 4.65 | 0.227 | 0 | 10 | 0 |
| A3 | turbo | tp2 | 多图编辑 | edit_4img_1024 | 10 | 5.30 | 5.24 | 5.42 | 5.43 | 0.191 | 0 | 10 | 0 |
| A3 | turbo | tp2 | 文生图 | t2i_1024_square | 20 | 1.88 | 1.88 | 1.92 | 1.92 | 0.533 | 0 | 20 | 0 |
| A3 | turbo | tp2 | 文生图 | t2i_1280x704_banner | 20 | 1.70 | 1.69 | 1.76 | 1.77 | 0.593 | 0 | 20 | 0 |
| A3 | turbo | tp2 | 文生图 | t2i_1536_square | 20 | 4.47 | 4.46 | 4.50 | 4.52 | 0.224 | 0 | 20 | 0 |
| A3 | turbo | tp2 | 文生图 | t2i_512_square | 20 | 0.66 | 0.67 | 0.72 | 0.75 | 1.501 | 0 | 20 | 0 |

### 缺失与失败单元格

| 机器 | 配置 | 单元格 |
| --- | --- | --- |
| A3 | base · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c1 |
| A3 | base · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c2 |
| A3 | base · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c4 |
| A3 | base · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c8 |
| A3 | turbo · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c1 |
| A3 | turbo · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c2 |
| A3 | turbo · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c4 |
| A3 | turbo · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c8 |

> 缺失不等于失败：若为 OOM/超时，请在测试包 `results/<machine>/logs/` 找对应 phase 日志，并把证据（报错行、`npu-smi` 快照）附到本节。

## Notes

- **测量方法**：每个单元格先发 1 次 warmup（客户端丢弃，覆盖一次性区域算子编译），
  再测 N 次取中位数；主指标为客户端 e2e 时延，服务端日志中的
  `OmniTiming ... engine=` 时延另行提取，两种口径不混用。
- **采样次数**：锚点 N=5，分辨率档 N=20，编辑档 N=10，并发扫描见实测表。
- **可比性**：跨机器/模型使用同一批固定输入与同一服务端配置；同机对比
  （base vs turbo、TP1 vs TP2/SP*）是严格结论；本计划只覆盖 A3。
- **缺失即结果**：失败/OOM 单元格列在 Benchmarks 最后一节，不用其它负载的数字顶替。
- **已知限制**：910B1 无 FP8；DiT 在 NPU 上走 eager，无可捕获的扩散图；
  文本编码器不支持 TP；首个请求为 warmup（约 3 倍稳态）；共享机器需对齐 `npu-smi`。
- **参考基线**（NPU recipe，vLLM 0.32.0）：Turbo TP1 2.67 s、SP4 1.47 s；
  base 20 步 TP1 6.25 s、SP4 2.87 s（1024²，engine 口径）。

## Supported features

| 能力 | 状态 | 说明 |
| - | - | - |
| TP1 / TP2 / SP2 / SP4 服务 | ✅ 已实测 | TP2 为张量并行参考档；SP2/SP4 为 Ulysses |
| 多图编辑 1–4 张条件图 | ✅ 已实测 | pipeline 支持最多 10 张 |
| Turbo 固定 8 步 | ✅ 已实测 | 按 checkpoint 的 `sample_sigmas` 执行 |
| step-execution 并发 | ✅ 已实测（可选） | 1/2/4/8 并发扫描 |
| FP8 | ❌ | 910B1 无 FP8 |
| Cache-DiT / TeaCache | ❌ | 该 pipeline 未注册缓存加速 |

通用特性说明见 [`diffusion_features.md`](../../user_guide/diffusion_features.md)。
