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

<!-- BENCHMARKS -->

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
