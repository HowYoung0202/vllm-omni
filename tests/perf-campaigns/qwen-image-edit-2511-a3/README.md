# Qwen-Image NPU A3 性能测试包

内部使用的性能测试包，用于在 **Atlas 800I A3** 的
`quay.io/ascend/vllm-omni:v0.34.0-a3` 容器中测量一个 Qwen-Image 模型。
本包的具体模型、矩阵、档位与 recipe 路径全部在 `campaign.json` 里（唯一设定来源）：
模型 HF ID / revision / 可选本地路径覆盖、任务与端点、生成参数（步数、CFG、
是否带 `guidance_scale`、不传 negative prompt）、负载列表（名称、数据集、宽高、
条件图数、N、预热、并发）、TP1/TP2/SP2/SP4 档位（设备与启动参数）、显存表要列出
的负载和回填的 recipe。两个 Qwen-Image 测试包（`qwen-image-2512-a3` 与
`qwen-image-edit-2511-a3`）的代码逐字节一致，只有 `campaign.json`、`inputs/`
和 recipe 不同；修改矩阵只需要编辑本包的 `campaign.json`，不需要改脚本。

## 前置条件

- 已在 A3 宿主机上检出对应脚本分支；仓库位置任意，脚本从自身位置推导仓库根目录，
  也支持 `REPO_DIR` 覆盖。脚本不写死 `/data` 或任何模型本地路径。
- 宿主机可执行 `docker`；`/mnt/sfs_turbo/ascend-ci-share-nv-action-vllm-benchmarks/`
  挂到容器的 `/root/.cache/`（HF 缓存共享盘），模型以 HF ID + `--revision` 引用。
- 容器镜像可拉取 `quay.io/ascend/vllm-omni:v0.34.0-a3`；不使用 `/data` 挂载。
- 容器内检出/同步本分支到任意目录（例如用 `docker cp` 把运行 `run_container.sh`
  的宿主机检出复制进容器）。之后所有脚本都在该检出目录内运行，并需要
  `python`（或 `PYTHON_BIN`）、`npu-smi` 和 NPU 设备可见。

## 三条命令

1) 在 A3 宿主机启动容器（容器名可配；同名容器已存在时会提示并退出，不会删除）：

```bash
bash tests/perf-campaigns/qwen-image-2512-a3/scripts/run_container.sh
# 或指定名称：
CONTAINER=my-a3-perf bash tests/perf-campaigns/qwen-image-2512-a3/scripts/run_container.sh
```

（`qwen-image-edit-2511-a3` 包把路径中的目录名替换为 `qwen-image-edit-2511-a3`。）

1) 进入容器，把本分支检出放到容器内任意路径后执行 `run_all.sh`：

```bash
docker exec -it qwen-image-2512-a3-perf bash
cd <容器内仓库检出目录>
bash tests/perf-campaigns/qwen-image-2512-a3/scripts/run_all.sh
```

`run_all.sh` 顺序执行：`setup_env.sh`（检查 `vllm_omni` 可导入且版本为 v0.34.0，
否则按旧脚本方式以 NPU 目标 editable 安装，并补齐 runner 依赖、导出
`VLLM_WORKER_MULTIPROC_METHOD=spawn` 与 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`）
→ `collect_env.sh`（校验输入 SHA256、解析 HF 缓存快照 revision、写
`results/<machine>/environment.json`）→ TP1 冒烟（每个任务 1 个负载、1 预热 + 1 请求）
→ 全部档位 → `fill_recipe.py` 回填 recipe → `make_evidence.sh` 打 evidence 包。
`MACHINE` 默认 `a3`，可用环境变量覆盖。

支持 `bash run_all.sh --skip-smoke` 和 `bash run_all.sh --profiles tp1,sp4`。
设备号可用 `DEVICES=4,5,6,7`（或 `DEVICES_TP1=...` 等）覆盖，机器是共享的。
断点续跑：已有成功 summary 的负载会自动跳过；`bash run_campaign.sh --force` 才重跑。
`run_campaign.sh` 单独使用：`--profile tp1|tp2|sp2|sp4`、`--only <负载名>`、`--smoke`。
`RUN_TAG` 可给产物文件名加后缀以隔离并行运行。

1) 取回产物（把分支和 evidence 包带回）：

- 在容器内（或从宿主机 `docker cp`）取回：
    - 回填后的 recipe（路径见 `campaign.json` 的 `recipe` 字段，位于
    `recipes/Qwen/`）
    - `tests/perf-campaigns/<slug>/results/<machine>/environment.json`
    - `tests/perf-campaigns/<slug>/results/<machine>/summaries/` 下全部 summary JSON
    - `tests/perf-campaigns/<slug>/results/<machine>/failures.json`
    - `tests/perf-campaigns/<slug>/evidence-<slug>-YYYYMMDD.tar.gz` 及其
    `.tar.gz.sha256`
- 在宿主机提交时，`.gitignore` 已忽略原始结果、日志、采样、样图和 evidence 包；
  只有回填后的 recipe、`environment.json`、summary JSON 和 `failures.json` 入库。

## 产物位置

- `results/<machine>/environment.json`：硬件/镜像 tag 与可拉取 digest
  （`RepoDigests`）、CANN、torch_npu、PyTorch、vLLM、vLLM-Omni 版本与 git SHA、
  驱动版本、所用环境变量、输入文件 SHA256 校验、HF 缓存快照目录及 revision 核对结果。
- `results/<machine>/configs/`：每个档位完整 runner 配置（`tp1.json` 等）及每次负载
  运行实际使用的 `runs/<profile>__<workload>.json`；`smoke.json` 为冒烟配置。
- `results/<machine>/summaries/<profile>/<workload>.json`：每个负载的汇总 JSON
  （中位数/P95/P99、成功/失败请求数、每个 die 的显存峰值与均值 GB、时间戳、
  git SHA、模型 revision、步数、CFG、宽高、条件图数等）；`fill_recipe.py` 只读它。
- `results/<machine>/raw/`、`results/<machine>/logs/`：runner 原始 JSON、客户端日志、
  完整运行日志。
- `results/<machine>/npu/`、`results/<machine>/timings/`：运行前/后 npu-smi 快照、
  运行中采样、提取出的 `OmniTiming` 行。
- `results/<machine>/samples/`：按 `campaign.json` 的 `sample_workloads` 保存的样图。
- `results/<machine>/failures.json`：当前仍失败/未通过的负载及原因。
- `evidence-<slug>-<日期>.tar.gz(.sha256)`：给审核人的 evidence 包，含
  `manifest.json`（git SHA、镜像 digest、模型 revision、矩阵、全部文件 SHA256 清单）、
  环境信息、配置、原始结果、日志、npu-smi 采样/快照、样图、输入文件及 SHA256SUMS、
  回填后的 `recipe.md` 快照。

## 失败了怎么看

- 每个负载失败不会中断后续负载；结束时会汇总到 `results/<machine>/failures.json`，
  并且 `run_campaign.sh` / `run_all.sh` 退出码非零。
- 查看对应完整日志：`results/<machine>/logs/run_<profile>_<workload>_<stamp>.log`；
  该负载的 summary JSON 中 `status=failed`、`error` 记录原因（OOM / timeout /
  HTTP 错误 / 未生成结果记录等）。
- 常见原因：显存不足（`npu-smi` 采样/前后快照在 `results/<machine>/npu/`）、启动或
  请求超时（检查日志里的 `DiffusionServer` / `HTTP` / `Timeout` 行）、共享卡被占用
  （可用 `DEVICES=...` 换卡后只重跑失败的负载）：
  `bash scripts/run_campaign.sh --profile sp2 --only <负载名>`。
- `fill_recipe.py` 对没有成功结果的格子写 `—`，并在该表格下方列出缺失格子和原因；
  修好重跑后再次执行 `python scripts/fill_recipe.py` 即可幂等回填。

## 消费端接口

- `python scripts/make_config.py [--profile tp1|tp2|sp2|sp4|all] [--only <name>] [--smoke] [--out PATH]`
  从 `campaign.json` 生成确定性 runner 配置（默认写到 `results/<MACHINE>/configs/`）。
- `python scripts/fill_recipe.py [--check]`：回填 `campaign.json` 指定的 recipe 的
  4 个标记区块；`--check` 只检查标记是否齐全并报告哪些区块还没有数据，不写文件，
  标记缺失时退出码非零。修改矩阵只需要编辑 `campaign.json`。
- `python scripts/selfcheck.py`：本地标准库自检（不需要 NPU/网络）。
