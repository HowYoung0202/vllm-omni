# Qwen-Image NPU A3 性能测试包

内部使用的性能测试包，用于在 **Atlas 800I A3**（16 卡 / 32 die）的
`quay.io/ascend/vllm-omni:v0.34.0-a3` 容器中测量一个 Qwen-Image 模型。
本包的具体模型、矩阵、档位、超时与回填目标全部在 `campaign.json` 里（唯一设定来源）：
模型 HF ID / revision / 可选本地路径覆盖、任务与端点、生成参数（步数、CFG、
是否带 `guidance_scale`、不传 negative prompt）、负载列表、TP1/TP2/SP2/SP4 档位、
`memory_table`、`memory_run`、`timeouts` 和 recipe 路径。两个 Qwen-Image 测试包
（`qwen-image-2512-a3` 与 `qwen-image-edit-2511-a3`）的代码逐字节一致，只有
`campaign.json`、`inputs/` 和 recipe 不同；裁剪矩阵只需要编辑本包的
`campaign.json`，不要改脚本。

## 前置条件

- 已在 A3 宿主机上克隆对应脚本分支（任意目录，推荐一个可读写的路径，例如
  `/root/vllm-omni`；不要依赖 `/data`，脚本不写死仓库路径或模型本地路径）。
- 宿主机可执行 `docker`；`/mnt/sfs_turbo/ascend-ci-share-nv-action-vllm-benchmarks/`
  挂到容器的 `/root/.cache/`（HF 缓存共享盘），模型以 HF ID + `--revision` 引用。
- 容器镜像可拉取 `quay.io/ascend/vllm-omni:v0.34.0-a3`；没有 `/data` 挂载。
- 容器内需要 `python`（或 `PYTHON_BIN`）、`npu-smi` 和 4 张空闲 NPU（共享卡可用
  `DEVICES=4,5,6,7` 或 `DEVICES_TP1=...` 等覆盖设备号）。
- 容器内能看到本分支检出（推荐做法：宿主机用 `REPO_DIR` 让容器同路径挂载）。

## 完整操作顺序

1. 在 A3 宿主机上克隆本分支到任意目录并记录检出路径：

   ```bash
   cd /root
   git clone <本仓库地址> vllm-omni   # 或把已有的分支检出放到 /root/vllm-omni
   cd vllm-omni
   SLUG="$(ls tests/perf-campaigns)"   # 本分支唯一包名，如 qwen-image-2512-a3
   ```

2. 在宿主机用推荐方式起容器（会额外把 `REPO_DIR` 同路径读写挂载进容器）：

   ```bash
   REPO_DIR="$PWD" bash "tests/perf-campaigns/$SLUG/scripts/run_container.sh"
   ```

   也可以指定容器名（默认 `<slug>-perf`，同名容器已存在时脚本只提示并退出，
   不会删除）：

   ```bash
   CONTAINER=my-a3-perf REPO_DIR="$PWD" bash "tests/perf-campaigns/$SLUG/scripts/run_container.sh"
   ```

   如果使用自己的容器命令：保证容器内能看到本分支检出（可以在自己的
   `docker run` 加 `-v <检出路径>:<检出路径>`，或起容器后用
   `docker cp <检出路径>/. <容器名>:<容器内路径>` 把分支复制进去）；脚本从自身
   位置推导仓库根目录，也支持 `REPO_DIR` 覆盖，所以容器内路径可以任意。不设
   `REPO_DIR` 时 `run_container.sh` 与原命令完全一致，不会额外添加挂载。

3. 进入容器，并在与宿主机相同的检出路径下执行一键流程：

   ```bash
   docker exec -it my-a3-perf bash
   cd /root/vllm-omni
   bash "tests/perf-campaigns/$SLUG/scripts/run_all.sh"
   ```

   `run_all.sh` 顺序执行：

   - `setup_env.sh`：检查 `vllm_omni` 可导入且版本为 v0.34.0；否则按旧脚本方式
     以 `VLLM_OMNI_TARGET_DEVICE=npu` editable 安装；补齐 runner 依赖；导出
     `VLLM_WORKER_MULTIPROC_METHOD=spawn` 与
     `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`；
   - `collect_env.sh`：校验输入文件 SHA256、采集环境/镜像 digest/版本/git SHA/
     驱动/环境变量、解析模型 HF 缓存快照 revision，写
     `results/<machine>/environment.json`（缺快照此时只告警）；
   - TP1 冒烟：1 个负载、1 条预热 + 1 条请求，验证模型起服务、端点、分辨率及
     两个 scale 参数；
   - `collect_env.sh --require-snapshot`：冒烟后再核对一次模型 revision 快照，
     仍未核对上就失败退出，不跑全量；
   - 四个档位时延：每个档位一次 pytest（同档全部负载共享一个服务进程）；
   - 显存运行：`memory_table` 里每个负载 × 每个档位单独起新服务，1 预热 + 2 请求，
     全程 `npu-smi` 采样并保存前后快照；
   - `fill_recipe.py` 回填 recipe，`make_evidence.sh` 打 evidence 包。

   常用参数：`bash run_all.sh --skip-smoke`、`bash run_all.sh --skip-memory`、
   `bash run_all.sh --profiles tp1,sp4`。

4. 取回产物（下面 `results/` 均相对本包目录 `tests/perf-campaigns/<slug>/`）：

   - 回填后的 recipe（路径见 `campaign.json` 的 `recipe` 字段，位于
     `recipes/Qwen/`）
   - `tests/perf-campaigns/<slug>/results/<machine>/environment.json`
   - `tests/perf-campaigns/<slug>/results/<machine>/summaries/latency/**/*.json` 与
     `tests/perf-campaigns/<slug>/results/<machine>/summaries/memory/**/*.json`（各负载汇总 JSON）
   - `tests/perf-campaigns/<slug>/results/<machine>/failures.json`
   - `tests/perf-campaigns/<slug>/evidence-<slug>-YYYYMMDD.tar.gz` 及其
     `.tar.gz.sha256`

   可以直接在容器内取走这些文件（或在宿主机用 `docker cp`）。`.gitignore` 已忽略
   原始 JSON、日志、npu-smi 采样、timings、configs、样图、冒烟产物和 evidence 包；
   只有回填后的 recipe、`environment.json`、summary JSON 和 `failures.json` 入库。

## 启动策略、汇总与超时

（以下 `results/` 路径均相对本包目录 `tests/perf-campaigns/<slug>/`。）

- 时延：每个档位只启动一次服务，该档位的所有负载放进同一个 runner 配置（一个
  `test_name`）由补丁里的 `DIFFUSION_REUSE_SERVER=1` 复用；完整档位配置在
  `results/<machine>/configs/<profile>.json`，某档位中途失败后只把该档位缺失/
  失败的负载写进 `configs/runs/latency__<profile>.json` 再跑一次服务。
- 显存：只对 `campaign.json` 的 `memory_table` 负载单独运行；每个「档位 × 负载」
  新起一次服务，使用 `memory_run` 的请求数（2）与预热（1），配置在
  `configs/runs/memory__<profile>__<workload>.json`；`fill_recipe.py` 的显存表只
  读取 `summaries/memory/`，绝不使用复用服务的时延阶段显存。
- 服务启动总数：全量跑完时，每个模型都是 4 次时延服务 + 8 次显存服务（
  `memory_table` 2 个负载 × 4 档）= **12 次**。
- 超时在 `campaign.json` 的 `timeouts` 里可调：`server_start_s`（服务启动等待，
  通过 `DIFFUSION_SERVER_TIMEOUT` 传给 runner）、`request_s`（单次请求总超时，
  通过 `DIFFUSION_REQUEST_TIMEOUT` + `scripts/lib/timeout_hook/sitecustomize.py`
  给 benchmark 客户端的 aiohttp `ClientSession` 设置总超时）以及
  `request_s_overrides`（按负载名覆盖；2048x2048 负载默认给 1800 秒，其余 900 秒）。
  同一档位一次跑多个负载时取该批负载的最大请求超时。

## 预计耗时与裁剪矩阵

- 全量（4 档时延 + 显存）预计约 **4–8 小时/模型**（取决于 A3 实测单请求时延、共享盘
  加载和队列等待；2048x2048 时延与 50/40 步长是主要耗时，本地无法预估更精确值，
  以真机计时为准）。仅时延（`--skip-memory`）会省去 8 次冷启动服务和显存采样；
  仅重跑失败负载会明显更快。
- 裁剪矩阵只需编辑本包 `campaign.json`（改前备份或提交回分支）：
    - 删减 `workloads` 中的工作负载（例如临时去掉 2048x2048 或某些分辨率）→ 时延
    运行与对应 `memory_table` 行都会减少；`memory_table` 中的名字必须仍在
    `workloads` 里；
    - 删减 `memory_table` → 只减少单独显存运行（以及显存表行）；
    - 删减 `profiles` 中的档位（保留的档位仍需满足固定 `serve_args` 定义）→ 同时
    减少时延与显存服务启动；也可以在命令行用 `--profiles tp1,sp4` 不落盘地选择；
    - 修改 `timeouts` / `memory_run` 可调整等待与显存采样请求数；
    - 只重跑指定负载：在包目录下执行
    `bash scripts/run_campaign.sh --profile sp2 --only <负载名>`
    （`--only` 可重复/逗号分隔；加 `--force` 强制重跑成功负载）。

## 失败了怎么看

- 某个负载/阶段失败不会吞掉：记录到 `results/<machine>/failures.json`（包含
  `run_kind`、`profile`、`workload`、`reason`、`timestamp`、summary 路径），
  `run_campaign.sh` / `run_all.sh` 退出码非零，并继续跑后续可执行的负载/档位。
- 查看完整日志：`results/<machine>/logs/run_<run_kind>_<profile>_..._<stamp>.log`；
  客户端日志在 `results/<machine>/raw/logs/`；`OmniTiming` 提取在
  `results/<machine>/timings/`；npu-smi 前后快照与采样在 `results/<machine>/npu/`。
- 常见原因：显存不足（OOM，看 npu 采样和日志）、服务启动或请求超时（timeout，
  可调大 `timeouts`）、共享卡被占用（换 `DEVICES` 后只重跑失败负载）。
- 续跑：直接重跑同一条 `run_all.sh`（或 `run_campaign.sh --profile ...`）。
    - 时延按档位内负载粒度续跑：已有成功 summary 的负载跳过；若某档位有缺失/失败，
    只用剩余负载起一次服务补跑；
    - 显存按单次运行续跑：已有成功 `summaries/memory/<profile>/<workload>.json`
    的跳过；失败或缺失的重新单独起服务；
    - `--force` 强制重跑；`--only` 只选指定负载；修好后重新执行
    `python scripts/fill_recipe.py` 即可幂等回填（`--check` 可只检查标记和哪些区块
    还没有数据，不写文件）。

## 产物位置

- `results/<machine>/environment.json`：硬件/镜像 tag 与可拉取 digest
  （`RepoDigests`）、OS、CANN、torch_npu、PyTorch、vLLM、vLLM-Ascend、
  vLLM-Omni 版本与 git SHA、驱动版本、所用环境变量、输入文件 SHA256 校验、
  HF 缓存快照目录及 revision 核对结果。
- `results/<machine>/configs/`：每个档位完整时延配置、`runs/` 下实际运行配置、
  `smoke.json`。
- `results/<machine>/summaries/latency/<profile>/<workload>.json` 与
  `results/<machine>/summaries/memory/<profile>/<workload>.json`：每个负载的汇总
  JSON（中位数/P95/P99、成功/失败请求数、每个 die 的显存峰值与均值 GB、时间戳、
  git SHA、模型 revision、步数、CFG、宽高、条件图数、`run_kind`、artifacts 路径）。
- `results/<machine>/raw/`、`logs/`、`npu/`、`timings/`、`samples/`、`smoke/`：
  runner 原始 JSON、日志、采样、样图与冒烟证据。
- `evidence-<slug>-<日期>.tar.gz(.sha256)`：给审核人的 evidence 包，含
  `manifest.json`（git SHA、镜像 digest、模型 revision、矩阵、timeouts、
  memory_run、全部文件 SHA256 清单）、环境信息、配置、原始结果、日志、npu-smi
  采样/快照、样图、输入文件及 SHA256SUMS、回填后的 `recipe.md` 快照。

## 已知限制

- **shellcheck**：当前本机环境没有系统 `shellcheck` 二进制，提交时只能跳过
  `Lint shell scripts` 这一个 hook（其余 pre-commit hooks 全部通过）；按约定不安装
  任何依赖、不做其他绕过。`.sh` 已用 `bash -n` 做过语法检查。请在具备 shellcheck
  的环境复核。
- 只能在真实 A3 上验证的部分：`docker run` / `REPO_DIR` 挂载与镜像 RepoDigests
  采集、容器内 `vllm_omni` 安装与依赖、HF 缓存 revision 快照与下载、`npu-smi`
  真实输出格式与解析、`vllm serve --revision ... --enforce-eager --trust-remote-code`
  以及 TP/Ulysses 启动参数、`/v1/images/generations` 与 `/v1/images/edits` 请求字段
  （包括 `true_cfg_scale=4.0` 与 edit 同时传 `guidance_scale=1.0`）、`DIFFUSION_REUSE_SERVER`
  的真实复用行为、`timeout_hook/sitecustomize.py` 在真实 aiohttp 下的单次请求超时
  行为、以及全部耗时与显存数据。
- 测试输入 prompts / ref1..3 图片复用自旧 Qwen-Image-2.1 资产（ref 图 1024x1024，
  t2i 20 条 seed 42–61，edit1/2/3 分别为 1/2/3 张条件图清单），公开仓库不含内部
  prompt 时以此为准；如需替换素材请同步更新 `inputs/assets/SHA256SUMS.txt`。
- `collect_env.sh` 在开始采集时缺少 revision 快照只告警继续；冒烟后
  `run_all.sh` 会强制要求 revision 已核对，否则在全量前失败退出。
- 2512 包保留了未使用的 `ref1..3.png` 并纳入输入 SHA256 清单，保持两包目录结构一致。
