## Summary

- 厂商：Qwen
- 模型：[`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1)、
  [`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo)（8 步蒸馏）
- 任务：文生图、多图编辑（单请求最多 10 张条件图）
- 模式：OpenAI 兼容在线服务（`/v1/images/generations`、`/v1/images/edits`）
- 硬件：Atlas 800I A3，Ascend 910B 系列，64 GB HBM/die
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
| 单 die HBM | 64 GB |
| 物理卡数 | 16 |
| 每档可见 die | 1（TP1）、2（TP2/SP2）、4（SP4） |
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

所需工具：`git`、`docker`、`curl`、`tar`、`jq`、`base64`、`python3`。

### 1. 启动容器（TP1 示例）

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

这是单 die 的 TP1 示例。TP2/SP2/SP4 需要增加对应的
`--device /dev/davinciN` 参数，见下方档位表。

### 2. 安装 vLLM-Omni 与客户端依赖

```bash
git clone -b v0.34.0 https://github.com/vllm-project/vllm-omni.git /data/vllm-omni
cd /data/vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e . --no-build-isolation
pip install pandas pillow aiohttp tqdm requests
```

### 3. Replay 输入

内部测试包已提供 `examples/Qwen-Image-2.1/`。如果缺失，可从 r3 证据包下载并复制：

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

所有客户端命令都在 `/data/vllm-omni`（仓库根）执行。manifest 位于
`$PROMPTS/...`；编辑任务的 `image_paths` 按仓库根解析。

### 4. 启动服务（TP1）

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0

vllm serve Qwen/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 1 --enforce-eager --trust-remote-code
```

`Qwen/Qwen-Image-2.1-Turbo` 是公开模型 ID。base 模型使用
`Qwen/Qwen-Image-2.1`，并在请求中设置 20 步。

### 测试档位

| 档位 | 示例可见 die | `--num-gpus` | 额外参数 |
| - | - | -: | - |
| TP1 | `0` | 1 | — |
| TP2 | `0,1` | 2 | `--tensor-parallel-size 2` |
| SP2 | `0,1` | 2 | `--ulysses-degree 2 --ulysses-mode strict` |
| SP4 | `0-3` | 4 | `--ulysses-degree 4 --ulysses-mode strict` |

表中 die 编号仅为示例。用 `npu-smi` 选择空闲 die，将
`ASCEND_RT_VISIBLE_DEVICES` 设为这些可见 die，并在 `docker run` 中增加
对应的 `--device /dev/davinciN`。

### Benchmark client

文生图（20 条 prompt，丢弃 1 次 warmup）：

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --host 127.0.0.1 --port 8091 --model Qwen/Qwen-Image-2.1-Turbo \
  --endpoint /v1/images/generations --task t2i \
  --dataset custom --dataset-path "$PROMPTS/t2i.jsonl" \
  --num-prompts 20 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 8 --seed 42 \
  --output-file t2i_1024_metrics.json
```

多图编辑（10 条 prompt，丢弃 1 次 warmup）：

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
  -F image=@"$ASSETS/ref1.png" -F image=@"$ASSETS/ref2.png" -F seed=42 \
  | jq -r '.data[0].b64_json' | base64 -d > edit.png
```

编辑图片来自 replay fixtures；请从仓库根运行。预期结果：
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
