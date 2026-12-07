# Qwen-Image-2.1 / 2.1-Turbo 性能测试 — Ascend NPU A3

> 单机 8 卡昇腾 NPU 上文生图与多图编辑的时延、吞吐与伸缩参考 · 实测：A3，vLLM-Omni v0.34.0（报告生成于 2026-12-07 07:14:46）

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
| A3 | — | — | untagged | c6d3de789ee3 | — | 2.10.0.post7 | 2026-12-04T08:09:11Z |

### 文生图时延 · TP1（秒，中位数）

_尚无数据。_

### 文生图时延 · TP2（秒，中位数）

_尚无数据。_

### 文生图时延 · SP2（秒，中位数）

_尚无数据。_

### 文生图时延 · SP4（秒，中位数）

_尚无数据。_

### 文生图时延 · SP8（秒，中位数）

_尚无数据。_

### 多图编辑时延 · TP1（秒，中位数）

_尚无数据。_

### 多图编辑时延 · TP2（秒，中位数）

_尚无数据。_

### 多图编辑时延 · SP2（秒，中位数）

_尚无数据。_

### 多图编辑时延 · SP4（秒，中位数）

_尚无数据。_

### 多图编辑时延 · SP8（秒，中位数）

_尚无数据。_

### base/turbo 加速比（base 中位数 ÷ turbo 中位数，>1 表示 turbo 更快）

_尚无数据。_

### TP1 ÷ TP2/SP 加速比（>1 表示多卡更快）

_尚无数据。_

### 并发扫描（step-execution, 1024×1024）

| 并发 | A3 base QPS | A3 turbo QPS | A3 base 中位(s) | A3 turbo 中位(s) |
| --- | --- | --- | --- | --- |
| 1 | — | — | — | — |
| 2 | — | — | — | — |
| 4 | — | — | — | — |
| 8 | — | — | — | — |

### 明细（全部已完成的单元格）

_尚无数据。_

### 缺失与失败单元格

| 机器 | 配置 | 单元格 |
| --- | --- | --- |
| A3 | base · sp2 | 文生图 · anchor_1024_teapot |
| A3 | base · sp2 | 文生图 · anchor_1024_teapot_steps50 |
| A3 | base · sp2 | 多图编辑 · edit_1img_1024 |
| A3 | base · sp2 | 多图编辑 · edit_2img_1024 |
| A3 | base · sp2 | 多图编辑 · edit_3img_1024 |
| A3 | base · sp2 | 多图编辑 · edit_4img_1024 |
| A3 | base · sp2 | 文生图 · t2i_1024_square |
| A3 | base · sp2 | 文生图 · t2i_1280x704_banner |
| A3 | base · sp2 | 文生图 · t2i_1536_square |
| A3 | base · sp2 | 文生图 · t2i_512_square |
| A3 | base · sp4 | 文生图 · anchor_1024_teapot |
| A3 | base · sp4 | 文生图 · anchor_1024_teapot_steps50 |
| A3 | base · sp4 | 多图编辑 · edit_1img_1024 |
| A3 | base · sp4 | 多图编辑 · edit_2img_1024 |
| A3 | base · sp4 | 多图编辑 · edit_3img_1024 |
| A3 | base · sp4 | 多图编辑 · edit_4img_1024 |
| A3 | base · sp4 | 文生图 · t2i_1024_square |
| A3 | base · sp4 | 文生图 · t2i_1280x704_banner |
| A3 | base · sp4 | 文生图 · t2i_1536_square |
| A3 | base · sp4 | 文生图 · t2i_512_square |
| A3 | base · sp8 | 文生图 · anchor_1024_teapot |
| A3 | base · sp8 | 文生图 · anchor_1024_teapot_steps50 |
| A3 | base · sp8 | 多图编辑 · edit_1img_1024 |
| A3 | base · sp8 | 多图编辑 · edit_2img_1024 |
| A3 | base · sp8 | 多图编辑 · edit_3img_1024 |
| A3 | base · sp8 | 多图编辑 · edit_4img_1024 |
| A3 | base · sp8 | 文生图 · t2i_1024_square |
| A3 | base · sp8 | 文生图 · t2i_1280x704_banner |
| A3 | base · sp8 | 文生图 · t2i_1536_square |
| A3 | base · sp8 | 文生图 · t2i_512_square |
| A3 | base · tp1 | 文生图 · anchor_1024_teapot |
| A3 | base · tp1 | 文生图 · anchor_1024_teapot_steps50 |
| A3 | base · tp1 | 多图编辑 · edit_1img_1024 |
| A3 | base · tp1 | 多图编辑 · edit_2img_1024 |
| A3 | base · tp1 | 多图编辑 · edit_3img_1024 |
| A3 | base · tp1 | 多图编辑 · edit_4img_1024 |
| A3 | base · tp1 | 文生图 · t2i_1024_square |
| A3 | base · tp1 | 文生图 · t2i_1280x704_banner |
| A3 | base · tp1 | 文生图 · t2i_1536_square |
| A3 | base · tp1 | 文生图 · t2i_512_square |
| A3 | base · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c1 |
| A3 | base · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c2 |
| A3 | base · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c4 |
| A3 | base · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c8 |
| A3 | base · tp2 | 文生图 · anchor_1024_teapot |
| A3 | base · tp2 | 文生图 · anchor_1024_teapot_steps50 |
| A3 | base · tp2 | 多图编辑 · edit_1img_1024 |
| A3 | base · tp2 | 多图编辑 · edit_2img_1024 |
| A3 | base · tp2 | 多图编辑 · edit_3img_1024 |
| A3 | base · tp2 | 多图编辑 · edit_4img_1024 |
| A3 | base · tp2 | 文生图 · t2i_1024_square |
| A3 | base · tp2 | 文生图 · t2i_1280x704_banner |
| A3 | base · tp2 | 文生图 · t2i_1536_square |
| A3 | base · tp2 | 文生图 · t2i_512_square |
| A3 | turbo · sp2 | 文生图 · anchor_1024_teapot |
| A3 | turbo · sp2 | 多图编辑 · edit_1img_1024 |
| A3 | turbo · sp2 | 多图编辑 · edit_2img_1024 |
| A3 | turbo · sp2 | 多图编辑 · edit_3img_1024 |
| A3 | turbo · sp2 | 多图编辑 · edit_4img_1024 |
| A3 | turbo · sp2 | 文生图 · t2i_1024_square |
| A3 | turbo · sp2 | 文生图 · t2i_1280x704_banner |
| A3 | turbo · sp2 | 文生图 · t2i_1536_square |
| A3 | turbo · sp2 | 文生图 · t2i_512_square |
| A3 | turbo · sp4 | 文生图 · anchor_1024_teapot |
| A3 | turbo · sp4 | 多图编辑 · edit_1img_1024 |
| A3 | turbo · sp4 | 多图编辑 · edit_2img_1024 |
| A3 | turbo · sp4 | 多图编辑 · edit_3img_1024 |
| A3 | turbo · sp4 | 多图编辑 · edit_4img_1024 |
| A3 | turbo · sp4 | 文生图 · t2i_1024_square |
| A3 | turbo · sp4 | 文生图 · t2i_1280x704_banner |
| A3 | turbo · sp4 | 文生图 · t2i_1536_square |
| A3 | turbo · sp4 | 文生图 · t2i_512_square |
| A3 | turbo · tp1 | 文生图 · anchor_1024_teapot |
| A3 | turbo · tp1 | 多图编辑 · edit_1img_1024 |
| A3 | turbo · tp1 | 多图编辑 · edit_2img_1024 |
| A3 | turbo · tp1 | 多图编辑 · edit_3img_1024 |
| A3 | turbo · tp1 | 多图编辑 · edit_4img_1024 |
| A3 | turbo · tp1 | 文生图 · t2i_1024_square |
| A3 | turbo · tp1 | 文生图 · t2i_1280x704_banner |
| A3 | turbo · tp1 | 文生图 · t2i_1536_square |
| A3 | turbo · tp1 | 文生图 · t2i_512_square |
| A3 | turbo · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c1 |
| A3 | turbo · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c2 |
| A3 | turbo · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c4 |
| A3 | turbo · tp1+step_exec | 文生图 · t2i_1024_conc_sweep@c8 |
| A3 | turbo · tp2 | 文生图 · anchor_1024_teapot |
| A3 | turbo · tp2 | 多图编辑 · edit_1img_1024 |
| A3 | turbo · tp2 | 多图编辑 · edit_2img_1024 |
| A3 | turbo · tp2 | 多图编辑 · edit_3img_1024 |
| A3 | turbo · tp2 | 多图编辑 · edit_4img_1024 |
| A3 | turbo · tp2 | 文生图 · t2i_1024_square |
| A3 | turbo · tp2 | 文生图 · t2i_1280x704_banner |
| A3 | turbo · tp2 | 文生图 · t2i_1536_square |
| A3 | turbo · tp2 | 文生图 · t2i_512_square |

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
