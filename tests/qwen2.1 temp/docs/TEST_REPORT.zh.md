# Qwen-Image-2.1 / 2.1-Turbo 性能测试 — Ascend NPU A3

> 单机 16 卡昇腾 NPU 上文生图与多图编辑的时延、吞吐与伸缩参考 · 实测：A3，vLLM-Omni v0.34.0（报告生成于 2026-12-08 15:13:08）

## Summary

- 厂商：Qwen
- 模型：[`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1)、
  [`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo)（8 步蒸馏）
- 任务：文生图、多图编辑（单请求最多 10 张条件图）
- 模式：OpenAI 兼容在线服务（`/v1/images/generations`、`/v1/images/edits`）
- 硬件：Atlas 800I A3，Ascend 910B 系列，64 GB HBM/卡
- 维护者：Community
- 测量范围：仅 A3、镜像 `quay.io/ascend/vllm-omni:v0.34.0-a3`。
  `Qwen-Image-2.1-NPU.md` 中的 910B1 / vLLM 0.32.0 数字是历史参考，
  **不是本镜像在本机上的测量结果**；A2/A5 不在本次范围。

## When to use this recipe

用于在单台 A3 上评估 Qwen-Image-2.1 系列的服务时延与伸缩：选择 base 还是 Turbo、
1/2/4 卡及张量并行/序列并行、分辨率与条件图数量如何影响时延。

## Supported model contract

| 项 | 约定 |
| - | - |
| 任务 | 文生图（t2i）、多图编辑（i2i） |
| 条件图 | 1–10 张；本测试取 1/2/3/4 张阶梯 |
| 输出尺寸 | 32 的倍数；本测试取 512²、1024²、1280×704、1536²，另有 2048² 极限探测 |
| 步数 | base 20（另测 50 步锚点）；Turbo 固定 8 步蒸馏网格 |
| CFG | `true_cfg_scale=1.0`；Turbo 不应设置 >1 |
| 部署档位 | TP1（1 卡）、TP2（2 卡张量并行）、SP2、SP4（Ulysses） |
| 服务端 | `vllm serve <model> --omni --enforce-eager --trust-remote-code` |

### 固定输入与采样次数

| 负载组 | 输入文件 | 种子 | 正式请求 N | warmup |
| - | - | - | -: | -: |
| 文生图分辨率阶梯（512²/1024²/1280×704/1536²） | `t2i.jsonl`（20 条） | 42–61 | 20 | 1 |
| 2048² 极限探测（单独运行） | `t2i.jsonl`（前 5 条） | 42–46 | 5 | 1 |
| teapot 锚点 | `anchor_teapot.jsonl`（1 条） | 42 | 5 | 1 |
| teapot 50 步锚点（仅 base） | `anchor_teapot.jsonl` | 42 | 5 | 1 |
| 多图编辑 1 图 | `edit1.jsonl`（5 条） | 1234–1238 | 10 | 1 |
| 多图编辑 2 图 | `edit2.jsonl`（3 条） | 1334–1336 | 10 | 1 |
| 多图编辑 3 图 | `edit3.jsonl`（3 条） | 2334–2336 | 10 | 1 |
| 多图编辑 4 图 | `edit4.jsonl`（3 条） | 2234–2236 | 10 | 1 |

测试素材、prompt、原始结果与自动化编排属于内部测试包，不随仓库同步；本文件给出
可复现的测量方法与证据位置。

## References

- GPU recipe：[`Qwen-Image-2.1.md`](/recipes/Qwen/Qwen-Image-2.1.md)
- NPU recipe（910B1 历史参考）：[`Qwen-Image-2.1-NPU.md`](/recipes/Qwen/Qwen-Image-2.1-NPU.md)
- Benchmark client：[`diffusion_benchmark_serving.py`](/benchmarks/diffusion/diffusion_benchmark_serving.py)
- 支持模型：[`supported_models.md`](/docs/models/supported_models.md)
- 扩散特性矩阵：[`diffusion_features.md`](/docs/user_guide/diffusion_features.md)
- 测量数据：[`results/a3`](https://github.com/HowYoung0202/vllm-omni/tree/qwen21-npu-perf-v034/tests/qwen2.1%20temp/results/a3)

## Hardware

| 项 | A3 |
| - | - |
| 加速器 | Ascend A3 |
| 单卡 HBM | 64 GB |
| 设备数 | 16（测试使用空闲卡） |
| 设备互联 | HCCS |
| 资格范围 | 单机、独占所选卡；共享机器需跑前/跑后 `npu-smi` 对齐 |

## Software environment

| 项 | 值 |
| - | - |
| 镜像 | `quay.io/ascend/vllm-omni:v0.34.0-a3`（digest 见 Benchmarks 的实测环境） |
| OS | 镜像自带 Ubuntu |
| vLLM / vLLM-Ascend | 0.34.0（镜像内） |
| vLLM-Omni | v0.34.0（官方仓库 `vllm-project/vllm-omni` tag `v0.34.0`，commit `06a28821a`） |
| 运行时 | CANN 9.3.0、`torch_npu` 2.10.0.post7、PyTorch 2.10.0+cpu、`triton_ascend` 3.6.0.post2 |
| 驱动 | Ascend HDK 25.5.0 |
| 环境变量 | `VLLM_WORKER_MULTIPROC_METHOD=spawn`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` |

## Command

```bash
export IMAGE=quay.io/ascend/vllm-omni:v0.34.0-a3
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
```

容器示例挂载 0–7；本机共有 16 卡，测试使用空闲卡，按实际卡调整 `--device`。

仓库自带的 benchmark client 还需要以下依赖：

```bash
pip install pandas pillow aiohttp tqdm requests
```

### 测试档位与启动命令

| 档位 | 设备数 | 关键参数 |
| - | - | - |
| TP1 | 1 | `--num-gpus 1` |
| TP2 | 2 | `--num-gpus 2 --tensor-parallel-size 2` |
| SP2 | 2 | `--num-gpus 2 --ulysses-degree 2 --ulysses-mode strict` |
| SP4 | 4 | `--num-gpus 4 --ulysses-degree 4 --ulysses-mode strict` |

公共参数：`--enforce-eager --trust-remote-code`。每个命令前用
`ASCEND_RT_VISIBLE_DEVICES` 选择空闲卡；`--num-gpus` 为卡数。

```bash
export ASCEND_RT_VISIBLE_DEVICES="<free-card-ids>"   # 替换为空闲卡号

# TP1（单卡）
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 1 --enforce-eager --trust-remote-code

# TP2（2 卡张量并行）
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 2 --tensor-parallel-size 2 \
  --enforce-eager --trust-remote-code

# SP2（2 卡 Ulysses）
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 2 --ulysses-degree 2 --ulysses-mode strict \
  --enforce-eager --trust-remote-code

# SP4（4 卡 Ulysses）
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 4 --ulysses-degree 4 --ulysses-mode strict \
  --enforce-eager --trust-remote-code
```

base 模型替换 checkpoint 路径与 `--served-model-name Qwen/Qwen-Image-2.1`，并按
请求设置 `num_inference_steps`（20 或 50）。

```bash
vllm serve /data/models/Qwen-Image-2.1 --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --num-gpus 1 --enforce-eager --trust-remote-code
```

将 `/data/models/...` 替换为本地 checkpoint 路径或 Hugging Face 仓库 id。

### Benchmark client

客户端按 JSONL 每行一个请求。最小文生图文件：

```jsonl
{"prompt": "A ceramic teapot on a wooden table", "seed": 42, "true_cfg_scale": 1.0}
```

编辑任务在行内增加 `image_paths`；路径从 `<repo>/tests` 解析（perf runner 的工作目录），
可用仓库相对路径或绝对路径：

```jsonl
{"prompt": "Picture 1 is the subject, Picture 2 is the background. Combine them.", "seed": 42, "image_paths": ["/abs/path/ref1.png", "/abs/path/ref2.png"]}
```

测量 1024² 文生图（20 条 prompt，丢弃 1 次 warmup）：

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --host 127.0.0.1 --port 8091 --model Qwen/Qwen-Image-2.1-Turbo \
  --endpoint /v1/images/generations --task t2i \
  --dataset custom --dataset-path fixed_inputs.jsonl \
  --num-prompts 20 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 8 --seed 42 \
  --output-file t2i_1024_metrics.json
```

`--dataset-path` 从仓库根解析；`image_paths` 从 `<repo>/tests` 解析。完整固定输入
是内部资产；任何同 schema 的 JSONL 都能复现方法，但只有相同输入的数字可横向比较。

## Verification

```bash
# 等待服务就绪，再检查健康接口
until curl -sf http://127.0.0.1:8091/health; do sleep 5; done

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
  -F image=@ref1.png -F image=@ref2.png -F seed=42 \
  | jq -r '.data[0].b64_json' | base64 -d > edit.png
```

将 `ref1.png`/`ref2.png` 替换为任意两张本地图片。预期结果：
`out.png`、`edit.png` 为非空 PNG（`test -s out.png`），接口返回 `200` 且包含
`data[0].b64_json`。

## Reproducibility

- **镜像与版本**：tag `quay.io/ascend/vllm-omni:v0.34.0-a3`，digest 见 Benchmarks
  的实测环境；vLLM-Omni 为官方 `v0.34.0` tag（`06a28821a`），vLLM 0.34.0。
  采集 digest：

  ```bash
  docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 \
    --format '{{.Id}} {{index .RepoDigests 0}}'
  ```

- **测量定义**：每个负载先发 1 次 warmup（丢弃，覆盖首次编译），再按固定输入表的
  N 发正式请求，并发度 1；主指标为客户端端到端中位数，另记录 P95/P99、QPS；
  服务端 `OmniTiming ... engine=` 单独提取，不与客户端口径混用。仅采用 `failed=0`
  的完整记录。
- **证据**：PR 附件包含：
  - `results/a3/raw/*.json`：延迟/加速比/明细表的原始记录（N=20/10/5）；
  - `evidence/per_request_*.jsonl`：5 条探针，含 `i`、`status`、`latency_s`；
  - `evidence/npu_mem_*.json`：每 die 的 `baseline_mb`、`peak_mb`、`delta_mb`；
  - `evidence/omni_timing_*.txt`：服务端 `OmniTiming` 行；
  - `evidence/sample_*.jpg`：原分辨率样图预览；
  - `environment.json`、`image_digest.txt`、`model_*.txt`、`SHA256SUMS`。
- **核对方法**：`sha256sum -c SHA256SUMS`；镜像与模型版本对照实测环境；表格每格取
  raw 中 `failed_requests=0` 的最新 `timestamp` 记录，比对 `latency_median`；探针确认
  5 行 `status=200`（中位数仅作抽查，不等同表格 N）；校验 `delta = peak - baseline`；
  样图分辨率与负载一致。
- **范围说明**：仅 A3 在 v0.34.0 镜像上重新测量；A2/A5 与 910B1 的数字为历史参考，
  不可读作本镜像的测量结果。

## Benchmarks (measured)

本节给出在单台 A3（16 卡昇腾 NPU，测试使用其中的空闲卡）上，对 Qwen-Image-2.1（20 步）与
Qwen-Image-2.1-Turbo（固定 8 步蒸馏网格）的在线服务性能实测结果。

**测试目的**：量化文生图与多图编辑在 TP1、TP2、SP2、SP4 四种并行配置下的时延与加速比，
验证 Turbo 相对 base 的收益，以及分辨率、条件图数量对时延的影响。

**测试方法**：固定 prompt 与条件图；每个负载先发 1 次 warmup（丢弃，覆盖首次算子编译），
再发 N 次请求，并发度为 1；记录客户端端到端时延（主指标为中位数，另含 P95/P99）、QPS
与峰值显存。服务端分别以 TP1、TP2、SP2、SP4 启动，表内数值为对应配置的中位数。

**测试步骤**：

1. 启动服务：`vllm serve <model> --omni --enforce-eager --trust-remote-code`，按档位附加
   `--num-gpus`、`--tensor-parallel-size` 或 Ulysses 参数，等待端口就绪；
2. 按负载发送请求：文生图走 `/v1/images/generations`，多图编辑走 `/v1/images/edits`
   （上传 1–4 张条件图）；
3. 每个负载完成 warmup 后测量 N 次，记录写入原始结果 JSON；
4. 汇总为时延表、加速比表与明细表；仅采用 `failed=0` 的完整记录，失败请求不参与统计。

### 实测环境

| 硬件 | 镜像 | digest | vllm-omni tag | commit | CANN | torch_npu | 测量时间 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 910 | quay.io/ascend/vllm-omni:v0.34.0-a3 | sha256:584e105786b3 | v0.34.0 | 06a28821a7f7 | CANN 9.3.0 | 2.10.0.post7 | 2026-12-07 |

### 文生图时延（秒，中位数）

| 模型 | 负载 | 步数 | N | TP1 | TP2 | SP2 | SP4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 1024x1024 | 50 | 5 | 15.35 | 9.37 | 9.39 | 5.62 |
| base | 512x512 | 20 | 20 | 1.75 | 1.35 | 1.37 | 1.40 |
| base | 1024x1024 | 20 | 20 | 6.34 | 4.06 | 4.04 | 2.52 |
| base | 1280x704 | 20 | 20 | 5.35 | 3.55 | 3.49 | 2.24 |
| base | 1536x1536 | 20 | 20 | 17.19 | 9.99 | 9.80 | 5.31 |
| base | 2048x2048 | 20 | 5 | 39.06 | 22.09 | 21.28 | 11.47 |
| turbo | 512x512 | 8 | 20 | 0.77 | 0.66 | 0.70 | 0.78 |
| turbo | 1024x1024 | 8 | 20 | 2.71 | 1.88 | 1.89 | 1.28 |
| turbo | 1280x704 | 8 | 20 | 2.29 | 1.70 | 1.67 | 1.12 |
| turbo | 1536x1536 | 8 | 20 | 7.27 | 4.47 | 4.40 | 2.60 |
| turbo | 2048x2048 | 8 | 5 | 16.37 | 9.65 | 9.35 | 5.32 |

### 多图编辑时延（秒，中位数）

| 模型 | 负载 | 步数 | N | TP1 | TP2 | SP2 | SP4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 1024x1024, 1 img | 20 | 10 | 8.14 | 5.21 | 5.21 | 3.55 |
| base | 1024x1024, 2 img | 20 | 10 | 10.09 | 6.39 | 6.46 | 6.16 |
| base | 1024x1024, 3 img | 20 | 10 | 12.13 | 7.74 | 7.93 | 7.11 |
| base | 1024x1024, 4 img | 20 | 10 | 14.23 | 9.03 | 9.47 | 8.79 |
| turbo | 1024x1024, 1 img | 8 | 10 | 3.77 | 2.66 | 2.88 | 2.10 |
| turbo | 1024x1024, 2 img | 8 | 10 | 4.93 | 3.38 | 3.71 | 2.93 |
| turbo | 1024x1024, 3 img | 8 | 10 | 6.17 | 4.39 | 4.76 | 3.78 |
| turbo | 1024x1024, 4 img | 8 | 10 | 7.50 | 5.30 | 5.90 | 4.58 |

### base/turbo 加速比（base 中位数 ÷ turbo 中位数，>1 表示 turbo 更快）

| 负载 | 任务 | TP1 加速比 | TP2 加速比 | SP2 加速比 | SP4 加速比 |
| --- | --- | --- | --- | --- | --- |
| 512x512 | 文生图 | 2.28× | 2.05× | 1.95× | 1.80× |
| 1024x1024 | 文生图 | 2.34× | 2.16× | 2.14× | 1.97× |
| 1280x704 | 文生图 | 2.33× | 2.09× | 2.09× | 2.00× |
| 1536x1536 | 文生图 | 2.36× | 2.24× | 2.23× | 2.04× |
| 2048x2048 | 文生图 | 2.39× | 2.29× | 2.28× | 2.15× |
| 1024x1024, 1 img | 多图编辑 | 2.16× | 1.96× | 1.81× | 1.69× |
| 1024x1024, 2 img | 多图编辑 | 2.05× | 1.89× | 1.74× | 2.10× |
| 1024x1024, 3 img | 多图编辑 | 1.97× | 1.76× | 1.66× | 1.88× |
| 1024x1024, 4 img | 多图编辑 | 1.90× | 1.71× | 1.60× | 1.92× |

### TP1 ÷ TP2/SP 加速比（>1 表示多卡更快）

| 模型 | 任务 | 负载 | TP2 加速比 | SP2 加速比 | SP4 加速比 |
| --- | --- | --- | --- | --- | --- |
| base | 文生图 | 512x512 | 1.30× | 1.28× | 1.25× |
| base | 文生图 | 1024x1024 | 1.56× | 1.57× | 2.51× |
| base | 文生图 | 1280x704 | 1.51× | 1.54× | 2.39× |
| base | 文生图 | 1536x1536 | 1.72× | 1.76× | 3.24× |
| base | 文生图 | 2048x2048 | 1.77× | 1.84× | 3.40× |
| base | 多图编辑 | 1024x1024, 1 img | 1.56× | 1.56× | 2.30× |
| base | 多图编辑 | 1024x1024, 2 img | 1.58× | 1.56× | 1.64× |
| base | 多图编辑 | 1024x1024, 3 img | 1.57× | 1.53× | 1.71× |
| base | 多图编辑 | 1024x1024, 4 img | 1.58× | 1.50× | 1.62× |
| turbo | 文生图 | 512x512 | 1.16× | 1.09× | 0.98× |
| turbo | 文生图 | 1024x1024 | 1.44× | 1.44× | 2.12× |
| turbo | 文生图 | 1280x704 | 1.35× | 1.37× | 2.05× |
| turbo | 文生图 | 1536x1536 | 1.63× | 1.65× | 2.79× |
| turbo | 文生图 | 2048x2048 | 1.70× | 1.75× | 3.08× |
| turbo | 多图编辑 | 1024x1024, 1 img | 1.42× | 1.31× | 1.79× |
| turbo | 多图编辑 | 1024x1024, 2 img | 1.46× | 1.33× | 1.68× |
| turbo | 多图编辑 | 1024x1024, 3 img | 1.41× | 1.30× | 1.63× |
| turbo | 多图编辑 | 1024x1024, 4 img | 1.42× | 1.27× | 1.64× |

### 显存占用（npu-smi baseline/peak）

| 并行 | 模型 | 任务 | 分辨率 | 设备数 | 平均基线 (MB) | 平均峰值 (MB) | 平均增量 (MB) | 总增量 (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP1 | base | 多图编辑 | 1024x1024 | 1 | 3176 | 48583 | 45407 | 45407 |
| TP2 | base | 多图编辑 | 1024x1024 | 2 | 8556 | 38205 | 29649 | 59298 |
| SP2 | base | 多图编辑 | 1024x1024 | 2 | 5632 | 50040 | 44408 | 88816 |
| SP4 | base | 多图编辑 | 1024x1024 | 4 | 3684 | 49320 | 45636 | 182544 |
| TP1 | base | 文生图 | 1024x1024 | 1 | 3174 | 40716 | 37542 | 37542 |
| TP1 | base | 文生图 | 1536x1536 | 1 | 3540 | 48005 | 44465 | 44465 |
| TP1 | base | 文生图 | 2048x2048 | 1 | 3175 | 57819 | 54644 | 54644 |
| TP1 | base | 文生图 | 512x512 | 1 | 3175 | 35923 | 32748 | 32748 |
| TP2 | base | 文生图 | 1024x1024 | 2 | 8520 | 34084 | 25564 | 51127 |
| TP2 | base | 文生图 | 1536x1536 | 2 | 8306 | 41536 | 33229 | 66458 |
| TP2 | base | 文生图 | 2048x2048 | 2 | 8570 | 51465 | 42895 | 85790 |
| TP2 | base | 文生图 | 512x512 | 2 | 3034 | 29646 | 26612 | 53225 |
| SP2 | base | 文生图 | 1024x1024 | 2 | 4607 | 41159 | 36552 | 73104 |
| SP2 | base | 文生图 | 1536x1536 | 2 | 4092 | 48615 | 44522 | 89045 |
| SP2 | base | 文生图 | 2048x2048 | 2 | 4607 | 58564 | 53957 | 107914 |
| SP2 | base | 文生图 | 512x512 | 2 | 3033 | 36674 | 33641 | 67282 |
| SP4 | base | 文生图 | 1024x1024 | 4 | 3309 | 41241 | 37932 | 151727 |
| SP4 | base | 文生图 | 1536x1536 | 4 | 3083 | 48592 | 45510 | 182038 |
| SP4 | base | 文生图 | 2048x2048 | 4 | 5165 | 59576 | 54411 | 217644 |
| SP4 | base | 文生图 | 512x512 | 4 | 3027 | 36717 | 33690 | 134760 |
| TP1 | turbo | 多图编辑 | 1024x1024 | 1 | 3176 | 48583 | 45407 | 45407 |
| TP2 | turbo | 多图编辑 | 1024x1024 | 2 | 8478 | 38204 | 29727 | 59454 |
| SP2 | turbo | 多图编辑 | 1024x1024 | 2 | 3037 | 50041 | 47004 | 94008 |
| SP4 | turbo | 多图编辑 | 1024x1024 | 4 | 4590 | 49362 | 44773 | 179091 |
| TP1 | turbo | 文生图 | 1024x1024 | 1 | 3169 | 40712 | 37543 | 37543 |
| TP1 | turbo | 文生图 | 2048x2048 | 1 | 3176 | 57821 | 54645 | 54645 |
| TP2 | turbo | 文生图 | 1024x1024 | 2 | 8015 | 34080 | 26066 | 52131 |
| TP2 | turbo | 文生图 | 2048x2048 | 2 | 8230 | 51467 | 43237 | 86474 |
| SP2 | turbo | 文生图 | 1024x1024 | 2 | 5116 | 41158 | 36042 | 72085 |
| SP2 | turbo | 文生图 | 2048x2048 | 2 | 3784 | 58564 | 54779 | 109558 |
| SP4 | turbo | 文生图 | 1024x1024 | 4 | 4588 | 41240 | 36652 | 146608 |
| SP4 | turbo | 文生图 | 2048x2048 | 4 | 4078 | 58522 | 54444 | 217775 |

### 明细（全部已完成的单元格）

| 模型 | 并行 | 任务 | 负载 | N | 中位(s) | 均值(s) | P95(s) | P99(s) | QPS | 峰值显存(MB) | 完成 | 失败 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | sp2 | 文生图 | 1024x1024 | 5 | 3.98 | 4.00 | 4.07 | 4.08 | 0.250 | 0 | 5 | 0 |
| base | sp2 | 文生图 | 1024x1024 | 5 | 9.39 | 9.40 | 9.42 | 9.42 | 0.106 | 0 | 5 | 0 |
| base | sp2 | 多图编辑 | 1024x1024, 1 img | 10 | 5.21 | 5.21 | 5.25 | 5.25 | 0.192 | 0 | 10 | 0 |
| base | sp2 | 多图编辑 | 1024x1024, 2 img | 10 | 6.46 | 6.47 | 6.53 | 6.55 | 0.155 | 0 | 10 | 0 |
| base | sp2 | 多图编辑 | 1024x1024, 3 img | 10 | 7.93 | 7.91 | 8.06 | 8.10 | 0.126 | 0 | 10 | 0 |
| base | sp2 | 多图编辑 | 1024x1024, 4 img | 10 | 9.47 | 9.46 | 9.56 | 9.58 | 0.106 | 0 | 10 | 0 |
| base | sp2 | 文生图 | 1024x1024 | 20 | 4.04 | 4.04 | 4.14 | 4.15 | 0.247 | 0 | 20 | 0 |
| base | sp2 | 文生图 | 1280x704 | 20 | 3.49 | 3.48 | 3.52 | 3.55 | 0.287 | 0 | 20 | 0 |
| base | sp2 | 文生图 | 1536x1536 | 20 | 9.80 | 9.80 | 9.89 | 9.91 | 0.102 | 0 | 20 | 0 |
| base | sp2 | 文生图 | 2048x2048 | 5 | 21.28 | 21.28 | 21.37 | 21.38 | 0.047 | 0 | 5 | 0 |
| base | sp2 | 文生图 | 512x512 | 20 | 1.37 | 1.38 | 1.46 | 1.51 | 0.727 | 0 | 20 | 0 |
| base | sp4 | 文生图 | 1024x1024 | 5 | 2.47 | 2.48 | 2.54 | 2.56 | 0.403 | 0 | 5 | 0 |
| base | sp4 | 文生图 | 1024x1024 | 5 | 5.62 | 5.62 | 5.68 | 5.69 | 0.178 | 0 | 5 | 0 |
| base | sp4 | 多图编辑 | 1024x1024, 1 img | 10 | 3.55 | 3.52 | 3.73 | 3.74 | 0.284 | 0 | 10 | 0 |
| base | sp4 | 多图编辑 | 1024x1024, 2 img | 10 | 6.16 | 5.84 | 6.64 | 6.67 | 0.171 | 0 | 10 | 0 |
| base | sp4 | 多图编辑 | 1024x1024, 3 img | 10 | 7.11 | 6.94 | 8.32 | 8.52 | 0.144 | 0 | 10 | 0 |
| base | sp4 | 多图编辑 | 1024x1024, 4 img | 10 | 8.79 | 8.79 | 9.85 | 9.88 | 0.114 | 0 | 10 | 0 |
| base | sp4 | 文生图 | 1024x1024 | 20 | 2.52 | 2.53 | 2.58 | 2.58 | 0.396 | 0 | 20 | 0 |
| base | sp4 | 文生图 | 1280x704 | 20 | 2.24 | 2.25 | 2.31 | 2.31 | 0.445 | 0 | 20 | 0 |
| base | sp4 | 文生图 | 1536x1536 | 20 | 5.31 | 5.32 | 5.39 | 5.42 | 0.188 | 0 | 20 | 0 |
| base | sp4 | 文生图 | 2048x2048 | 5 | 11.47 | 11.46 | 11.56 | 11.57 | 0.087 | 0 | 5 | 0 |
| base | sp4 | 文生图 | 512x512 | 20 | 1.40 | 1.40 | 1.50 | 1.50 | 0.714 | 0 | 20 | 0 |
| base | tp1 | 文生图 | 1024x1024 | 5 | 6.29 | 6.29 | 6.29 | 6.29 | 0.159 | 0 | 5 | 0 |
| base | tp1 | 文生图 | 1024x1024 | 5 | 15.35 | 15.35 | 15.35 | 15.35 | 0.065 | 0 | 5 | 0 |
| base | tp1 | 多图编辑 | 1024x1024, 1 img | 10 | 8.14 | 8.15 | 8.15 | 8.15 | 0.123 | 0 | 10 | 0 |
| base | tp1 | 多图编辑 | 1024x1024, 2 img | 10 | 10.09 | 10.09 | 10.10 | 10.10 | 0.099 | 0 | 10 | 0 |
| base | tp1 | 多图编辑 | 1024x1024, 3 img | 10 | 12.13 | 12.13 | 12.14 | 12.14 | 0.082 | 0 | 10 | 0 |
| base | tp1 | 多图编辑 | 1024x1024, 4 img | 10 | 14.23 | 14.23 | 14.24 | 14.24 | 0.070 | 0 | 10 | 0 |
| base | tp1 | 文生图 | 1024x1024 | 20 | 6.34 | 6.34 | 6.34 | 6.34 | 0.158 | 0 | 20 | 0 |
| base | tp1 | 文生图 | 1280x704 | 20 | 5.35 | 5.35 | 5.36 | 5.36 | 0.187 | 0 | 20 | 0 |
| base | tp1 | 文生图 | 1536x1536 | 20 | 17.19 | 17.18 | 17.20 | 17.20 | 0.058 | 0 | 20 | 0 |
| base | tp1 | 文生图 | 2048x2048 | 5 | 39.06 | 39.06 | 39.07 | 39.07 | 0.026 | 0 | 5 | 0 |
| base | tp1 | 文生图 | 512x512 | 20 | 1.75 | 1.75 | 1.75 | 1.75 | 0.572 | 0 | 20 | 0 |
| base | tp2 | 文生图 | 1024x1024 | 5 | 4.00 | 4.02 | 4.08 | 4.08 | 0.249 | 0 | 5 | 0 |
| base | tp2 | 文生图 | 1024x1024 | 5 | 9.37 | 9.38 | 9.40 | 9.41 | 0.107 | 0 | 5 | 0 |
| base | tp2 | 多图编辑 | 1024x1024, 1 img | 10 | 5.21 | 5.21 | 5.28 | 5.30 | 0.192 | 0 | 10 | 0 |
| base | tp2 | 多图编辑 | 1024x1024, 2 img | 10 | 6.39 | 6.39 | 6.51 | 6.52 | 0.156 | 0 | 10 | 0 |
| base | tp2 | 多图编辑 | 1024x1024, 3 img | 10 | 7.74 | 7.73 | 7.81 | 7.82 | 0.129 | 0 | 10 | 0 |
| base | tp2 | 多图编辑 | 1024x1024, 4 img | 10 | 9.03 | 9.01 | 9.15 | 9.15 | 0.111 | 0 | 10 | 0 |
| base | tp2 | 文生图 | 1024x1024 | 20 | 4.06 | 4.06 | 4.13 | 4.17 | 0.247 | 0 | 20 | 0 |
| base | tp2 | 文生图 | 1280x704 | 20 | 3.55 | 3.56 | 3.63 | 3.64 | 0.281 | 0 | 20 | 0 |
| base | tp2 | 文生图 | 1536x1536 | 20 | 9.99 | 9.99 | 10.09 | 10.09 | 0.100 | 0 | 20 | 0 |
| base | tp2 | 文生图 | 2048x2048 | 5 | 22.09 | 22.05 | 22.13 | 22.14 | 0.045 | 0 | 5 | 0 |
| base | tp2 | 文生图 | 512x512 | 20 | 1.35 | 1.36 | 1.44 | 1.45 | 0.735 | 0 | 20 | 0 |
| turbo | sp2 | 文生图 | 1024x1024 | 5 | 1.84 | 1.84 | 1.89 | 1.89 | 0.543 | 0 | 5 | 0 |
| turbo | sp2 | 多图编辑 | 1024x1024, 1 img | 10 | 2.88 | 2.87 | 2.91 | 2.92 | 0.349 | 0 | 10 | 0 |
| turbo | sp2 | 多图编辑 | 1024x1024, 2 img | 10 | 3.71 | 3.70 | 3.79 | 3.80 | 0.271 | 0 | 10 | 0 |
| turbo | sp2 | 多图编辑 | 1024x1024, 3 img | 10 | 4.76 | 4.75 | 4.87 | 4.89 | 0.210 | 0 | 10 | 0 |
| turbo | sp2 | 多图编辑 | 1024x1024, 4 img | 10 | 5.90 | 6.13 | 7.00 | 7.06 | 0.163 | 0 | 10 | 0 |
| turbo | sp2 | 文生图 | 1024x1024 | 20 | 1.89 | 1.89 | 1.96 | 1.97 | 0.530 | 0 | 20 | 0 |
| turbo | sp2 | 文生图 | 1280x704 | 20 | 1.67 | 1.67 | 1.71 | 1.71 | 0.600 | 0 | 20 | 0 |
| turbo | sp2 | 文生图 | 1536x1536 | 20 | 4.40 | 4.40 | 4.50 | 4.51 | 0.227 | 0 | 20 | 0 |
| turbo | sp2 | 文生图 | 2048x2048 | 5 | 9.35 | 9.35 | 9.46 | 9.48 | 0.107 | 0 | 5 | 0 |
| turbo | sp2 | 文生图 | 512x512 | 20 | 0.70 | 0.71 | 0.79 | 0.79 | 1.410 | 0 | 20 | 0 |
| turbo | sp4 | 文生图 | 1024x1024 | 5 | 1.22 | 1.22 | 1.24 | 1.24 | 0.817 | 0 | 5 | 0 |
| turbo | sp4 | 多图编辑 | 1024x1024, 1 img | 10 | 2.10 | 2.10 | 2.17 | 2.18 | 0.477 | 0 | 10 | 0 |
| turbo | sp4 | 多图编辑 | 1024x1024, 2 img | 10 | 2.93 | 2.96 | 3.14 | 3.19 | 0.338 | 0 | 10 | 0 |
| turbo | sp4 | 多图编辑 | 1024x1024, 3 img | 10 | 3.78 | 3.78 | 3.90 | 3.90 | 0.265 | 0 | 10 | 0 |
| turbo | sp4 | 多图编辑 | 1024x1024, 4 img | 10 | 4.58 | 4.62 | 4.82 | 4.83 | 0.216 | 0 | 10 | 0 |
| turbo | sp4 | 文生图 | 1024x1024 | 20 | 1.28 | 1.29 | 1.36 | 1.38 | 0.777 | 0 | 20 | 0 |
| turbo | sp4 | 文生图 | 1280x704 | 20 | 1.12 | 1.12 | 1.17 | 1.18 | 0.893 | 0 | 20 | 0 |
| turbo | sp4 | 文生图 | 1536x1536 | 20 | 2.60 | 2.60 | 2.65 | 2.65 | 0.385 | 0 | 20 | 0 |
| turbo | sp4 | 文生图 | 2048x2048 | 5 | 5.32 | 5.40 | 5.64 | 5.67 | 0.185 | 0 | 5 | 0 |
| turbo | sp4 | 文生图 | 512x512 | 20 | 0.78 | 0.78 | 0.88 | 0.90 | 1.285 | 0 | 20 | 0 |
| turbo | tp1 | 文生图 | 1024x1024 | 5 | 2.67 | 2.67 | 2.67 | 2.67 | 0.375 | 0 | 5 | 0 |
| turbo | tp1 | 多图编辑 | 1024x1024, 1 img | 10 | 3.77 | 3.77 | 3.77 | 3.77 | 0.265 | 0 | 10 | 0 |
| turbo | tp1 | 多图编辑 | 1024x1024, 2 img | 10 | 4.93 | 4.93 | 4.94 | 4.94 | 0.203 | 0 | 10 | 0 |
| turbo | tp1 | 多图编辑 | 1024x1024, 3 img | 10 | 6.17 | 6.17 | 6.18 | 6.19 | 0.162 | 0 | 10 | 0 |
| turbo | tp1 | 多图编辑 | 1024x1024, 4 img | 10 | 7.50 | 7.50 | 7.51 | 7.51 | 0.133 | 0 | 10 | 0 |
| turbo | tp1 | 文生图 | 1024x1024 | 20 | 2.71 | 2.71 | 2.72 | 2.72 | 0.369 | 0 | 20 | 0 |
| turbo | tp1 | 文生图 | 1280x704 | 20 | 2.29 | 2.29 | 2.30 | 2.30 | 0.436 | 0 | 20 | 0 |
| turbo | tp1 | 文生图 | 1536x1536 | 20 | 7.27 | 7.27 | 7.28 | 7.28 | 0.138 | 0 | 20 | 0 |
| turbo | tp1 | 文生图 | 2048x2048 | 5 | 16.37 | 16.36 | 16.38 | 16.38 | 0.061 | 0 | 5 | 0 |
| turbo | tp1 | 文生图 | 512x512 | 20 | 0.77 | 0.77 | 0.77 | 0.77 | 1.306 | 0 | 20 | 0 |
| turbo | tp2 | 文生图 | 1024x1024 | 5 | 1.87 | 1.87 | 1.88 | 1.88 | 0.536 | 0 | 5 | 0 |
| turbo | tp2 | 多图编辑 | 1024x1024, 1 img | 10 | 2.66 | 2.65 | 2.70 | 2.72 | 0.377 | 0 | 10 | 0 |
| turbo | tp2 | 多图编辑 | 1024x1024, 2 img | 10 | 3.38 | 3.40 | 3.50 | 3.51 | 0.294 | 0 | 10 | 0 |
| turbo | tp2 | 多图编辑 | 1024x1024, 3 img | 10 | 4.39 | 4.40 | 4.61 | 4.65 | 0.227 | 0 | 10 | 0 |
| turbo | tp2 | 多图编辑 | 1024x1024, 4 img | 10 | 5.30 | 5.24 | 5.42 | 5.43 | 0.191 | 0 | 10 | 0 |
| turbo | tp2 | 文生图 | 1024x1024 | 20 | 1.88 | 1.88 | 1.92 | 1.92 | 0.533 | 0 | 20 | 0 |
| turbo | tp2 | 文生图 | 1280x704 | 20 | 1.70 | 1.69 | 1.76 | 1.77 | 0.593 | 0 | 20 | 0 |
| turbo | tp2 | 文生图 | 1536x1536 | 20 | 4.47 | 4.46 | 4.50 | 4.52 | 0.224 | 0 | 20 | 0 |
| turbo | tp2 | 文生图 | 2048x2048 | 5 | 9.65 | 9.61 | 9.74 | 9.75 | 0.104 | 0 | 5 | 0 |
| turbo | tp2 | 文生图 | 512x512 | 20 | 0.66 | 0.67 | 0.72 | 0.75 | 1.501 | 0 | 20 | 0 |


## Notes

- **TP2 观察**：本机 A3 上 TP2 相对 TP1 约 1.5×，与 910B1 recipe 中“TP2 ≈ TP1”的
  历史结论不同；这是不同硬件/版本下的观察，若需结论应在同一机器复测。
- **显存**：NPU 响应未提供 `usage.peak_memory_mb`，明细表该列不可用于结论；内存
  按 `npu-smi` baseline/peak 方法评估，见 Reproducibility。
- **显存表**：同一测试的多张卡取平均；分辨率和任务由采集参数决定（无后缀默认 1024² 文生图）；`设备数` 为该测试使用的 die 数；`平均增量 = 平均峰值 − 平均基线`，跨卡判断占用时看增量；“总增量”是各 die 增量之和。
- **显存与并行**：Ulysses（SP）切分序列/token，不切分权重，每个 rank 仍持有完整文本编码器/DiT/VAE；batch 1 下激活占比小，所以 SP4 的单卡增量接近 TP1，而 TP2 因切分权重明显更低。SP4 的收益是时延，不是单卡显存；按总增量看，SP2/SP4 反而更高。
- **2048² 极限档**：单独运行，不重跑常规矩阵；2048² 下 SP4 仍是最快档，显存以 `npu-smi` baseline/peak 为准。
- **测量局限**：单机、单次测量、共享主机；小于约 5% 的差异视为噪声，尤其是 512²
  的四卡档。
  SP4 1.47 s，base TP1 6.25 s、SP4 2.87 s，来自 910B1 / vLLM 0.32.0，不是本镜像测量。

## Supported features

| 能力 | 状态 | 说明 |
| - | - | - |
| TP1 / TP2 / SP2 / SP4 服务 | ✅ A3 已实测 | TP2 为张量并行参考档；SP2/SP4 为 Ulysses |
| 多图编辑 1–4 张条件图 | ✅ A3 已实测 | pipeline 支持最多 10 张 |
| Turbo 固定 8 步 | ✅ A3 已实测 | 按 checkpoint 的 `sample_sigmas` 执行 |
| FP8 | ❌ | 910B 系列无 FP8 |
| Cache-DiT / TeaCache | ❌ | 该 pipeline 未注册缓存加速 |

通用特性说明见 [`diffusion_features.md`](/docs/user_guide/diffusion_features.md)。

## Additional resources

- [Qwen-Image-2.1.md](/recipes/Qwen/Qwen-Image-2.1.md) — GPU 指南（CUDA Graph、FP8、前缀 KV 缓存）
- [Qwen-Image-2.1-NPU.md](/recipes/Qwen/Qwen-Image-2.1-NPU.md) — 910B1 历史 NPU 参考
- [NPU 安装](/docs/getting_started/installation/npu.md)
- 测量证据：[results/a3](https://github.com/HowYoung0202/vllm-omni/tree/qwen21-npu-perf-v034/tests/qwen2.1%20temp/results/a3)
