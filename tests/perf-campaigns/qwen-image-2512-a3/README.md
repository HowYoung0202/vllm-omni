# Qwen-Image NPU A3 性能测试包

内部使用的性能测试包，用于在 **Atlas 800I A3**（16 卡 / 32 die）的
`quay.io/ascend/vllm-omni:v0.34.0-a3` 容器中测量一个 Qwen-Image 模型。
本包的具体模型、矩阵、档位、超时与回填目标全部在 `campaign.json` 里（唯一设定来源）：
模型 HF ID / revision / 可选本地路径覆盖（平台绝对路径或 POSIX 绝对路径）、任务与端点、
生成参数（`steps`、`true_cfg_scale`、`guidance_scale`、`negative_prompt`（`null` 或字符串，
纯空格 `" "` 保留用于开启 true CFG）、`warmup_num_inference_steps`（缺省 2））、负载列表
（含可选 `label`）、`sample_workloads`、`max_samples_per_cell`（可选，正整数或 `null`）、
TP1/TP2/SP2/SP4 档位（`serve_args` 可选 `vae-use-tiling`）、`memory_table`、`memory_run`、
`timeouts` 和 recipe 路径。两个 Qwen-Image 测试包
（`qwen-image-2512-a3` 与 `qwen-image-edit-2511-a3`）的代码逐字节一致，只有
`campaign.json`、`inputs/` 和 recipe 不同；裁剪矩阵只需要编辑本包的
`campaign.json`，不要改脚本。

## 一键命令（容器内）

在容器内进入本分支检出目录后，只需执行一条命令即可完成测试、回填和 evidence 打包：

```bash
cd /root/vllm-omni   # 或容器内任意检出路径
bash tests/perf-campaigns/<slug>/scripts/run_all.sh
```

其中 `<slug>` 为本分支唯一包名（`qwen-image-2512-a3` 或 `qwen-image-edit-2511-a3`）。
脚本开头会打印一行概览（`slug`、模型 HF ID 与 revision、档位、负载数、预计服务启动
次数），随后顺序执行：`setup_env` → `collect_env` → TP1 冒烟（模型由冒烟阶段的
`vllm serve` 按 HF ID + `--revision` 自行解析/下载）→ 模型 revision
快照核对（`--require-snapshot`）→ 4 档时延 → 独立显存运行 → `fill_recipe` →
`make_evidence`。
镜像 digest 会自动按 `IMAGE_REPO_DIGEST`/`IMAGE_DIGEST` → `/var/tmp/vllm-omni-image-metadata.json`
→ registry 查询（由 `campaign.json` 的 `image.tag` 查 manifest 的
`Docker-Content-Digest`）顺序获取，通常无需手动 export；只有三种来源都失败时才会打印
WARNING 提示手动设置。
常用参数：`--skip-smoke`、`--skip-memory`、`--profiles tp1,sp4`；`--help` 查看全部。

## 前置条件

- 已在 A3 宿主机上克隆对应脚本分支（任意目录，推荐一个可读写的路径，例如
  `/root/vllm-omni`；不要依赖 `/data`，脚本不写死仓库路径或模型本地路径）。
- 宿主机可执行 `docker`；`/mnt/sfs_turbo/ascend-ci-share-nv-action-vllm-benchmarks/`
  挂到容器的 `/root/.cache/`（HF 缓存共享盘），模型以 HF ID + `--revision` 引用。
- 容器镜像可拉取 `quay.io/ascend/vllm-omni:v0.34.0-a3`；没有 `/data` 挂载。
- 容器内需要 `python`（或 `PYTHON_BIN`）、`npu-smi`、GNU `timeout` 和 4 张空闲 NPU
  （共享卡可用 `DEVICES=4,5,6,7` 或 `DEVICES_TP1=...` 等覆盖设备号）。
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

   自备容器方式优先自动从 registry 解析镜像 digest（由 `campaign.json` 的
   `image.tag` 查询 `Docker-Content-Digest`，需要容器内 `curl` 能访问 registry）；
   解析成功会打印一行说明并提示可用宿主机 `docker image inspect ... RepoDigests`
   核对。若容器无法访问 registry 或查询失败，也可以手动设置 `IMAGE_REPO_DIGEST`，例如：

   ```bash
   IMAGE_REPO_DIGEST="$(docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 \
     --format '{{index .RepoDigests 0}}')"
   export IMAGE_REPO_DIGEST
   ```

   或在容器内写入 `/var/tmp/vllm-omni-image-metadata.json`（内容至少含
   `{"repo_digests": ["<repo-digest>"]}`）。只有环境变量、元数据文件和 registry
   查询都拿不到 digest 时，`collect_env.sh` 才会打印醒目的 `WARNING`，recipe 的
   digest 列会是 `not collected`。

3. 进入容器，并在与宿主机相同的检出路径下执行一键流程：

   ```bash
   docker exec -it my-a3-perf bash
   cd /root/vllm-omni
   bash "tests/perf-campaigns/$SLUG/scripts/run_all.sh"
   ```

   `run_all.sh` 顺序执行：

   - `setup_env.sh`：在仓库目录之外（默认 cwd `/tmp`，可用 `SETUP_PROBE_CWD` 覆盖）执行
     `python -m lib.setup_env check`，只检查镜像里已安装运行时 `vllm_omni` 的版本与
     `__file__`（版本来源先 `importlib.metadata.version("vllm-omni")`，取不到再回退
     模块 `__version__`，与 `environment.py` 运行时探测共用同一逻辑）；打印
     `vllm_omni.__version__` 与 `vllm_omni.__file__`。运行时包可导入且版本为 `0.34.0`
     （允许前导 `v`）时完全跳过 pip install；`0.34.0+...`、`0.34.0.postN`
     （含可选 `+...` 后缀）变体也跳过安装，但打印一行 `WARNING` 说明不是精确
     `0.34.0`，原始版本字符串记入 `setup_env.json`（`runtime_version`）与
     `environment.json`（`vllm_omni_version`）；其他版本（如 `0.34.1.dev...`、`dev`）
     或探测失败时报错退出（不会自动替换镜像安装）；只有运行时包不可导入时才在原
     `REPO_DIR` 下执行原有参数的 editable 安装
     （`VLLM_OMNI_TARGET_DEVICE=npu ... pip install -v -e . --no-build-isolation
     --extra-index-url ...`）。安装后执行 `lib.setup_env post-install` 再探测：只有
     可导入且版本可接受（精确或变体）时才把 `results/<machine>/setup_env.json` 记为
     `installed_by_setup: true`（并记录原始 `runtime_version`/`version_status`），
     探测失败则命令返回非零、脚本退出且状态写为 `installed_by_setup: false`（不会留
     `true`）；`collect_env.sh` 会把 `installed_by_setup` 写入
     `environment.json`。随后补齐 runner 依赖并导出 `VLLM_WORKER_MULTIPROC_METHOD=spawn` 与
     `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`；
   - `collect_env.sh`：校验输入文件 SHA256、采集环境/镜像 digest/版本/git SHA/
     驱动/环境变量、解析模型 HF 缓存快照 revision，写
     `results/<machine>/environment.json`（缺快照此时只告警；镜像 digest 按环境变量 →
     元数据文件 → registry 查询顺序自动获取并打印来源；三者都缺才打印醒目 WARNING）；
   - TP1 冒烟：1 个负载、1 条预热 + 1 条请求，模型由 `vllm serve` 按 HF ID
     - `--revision` 自行解析/下载，验证模型起服务、端点、分辨率及两个 scale 参数；
   - `collect_env.sh --require-snapshot`：冒烟后再核对一次模型 revision 快照，
     仍未核对上就失败退出，不跑全量；
   - 四个档位时延：每个档位一次 pytest（同档全部负载共享一个服务进程）；
   - 显存运行：`memory_table` 里每个负载 × 每个档位单独起新服务，1 预热 + 2 请求，
     全程 `npu-smi` 采样并保存前后快照；
   - `fill_recipe.py` 回填 recipe，`make_evidence.sh` 打 evidence 包。

   常用参数：`bash run_all.sh --skip-smoke`、`bash run_all.sh --skip-memory`、
   `bash run_all.sh --profiles tp1,sp4`。`run_all.sh` 在 `run_campaign.sh` 失败时仍会
   继续执行 `fill_recipe.py` 和 `make_evidence.sh`（便于保留已测数据和打包部分
   evidence），并以最先出现的非零退出码结束；最终仍是失败退出。
   `run_campaign.sh --smoke` 忽略 `--only`、`--force`、`--skip-memory`，只跑 TP1 冒烟。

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

## 启动策略、汇总、超时与 runner 补丁

（以下 `results/` 路径均相对本包目录 `tests/perf-campaigns/<slug>/`。）

- 时延：每个档位只启动一次服务，该档位的所有负载放进同一个 runner 配置（一个
  `test_name`）由补丁里的 `DIFFUSION_REUSE_SERVER=1` 复用；完整档位配置在
  `results/<machine>/configs/<profile>.json`，某档位中途失败后只把该档位缺失/
  失败的负载写进 `configs/runs/latency__<profile>.json` 再跑一次服务。
- 显存：只对 `campaign.json` 的 `memory_table` 负载单独运行；每个「档位 × 负载」
  新起一次服务，使用 `memory_run` 的请求数（1）与预热（1，2 步 warmup），配置在
  `configs/runs/memory__<profile>__<workload>.json`；`fill_recipe.py` 的显存表只
  读取 `summaries/memory/`，绝不使用复用服务的时延阶段显存。显存峰值必须来自
  运行期间的 `npu-smi` 采样；缺采样或采样不完整时 summary 记为失败、峰值留空，
  不会用运行前/后的单次快照补值。
- 服务启动总数：全量跑完时，每个模型都是 4 次时延服务 + 8 次显存服务（
  `memory_table` 2 个负载 × 4 档）= **12 次**。
- 超时在 `campaign.json` 的 `timeouts` 里可调，所有值必须是正整数：
  `server_start_s`（服务启动等待，通过 `DIFFUSION_SERVER_TIMEOUT` 传给 runner）、
  `request_s`（单次请求总超时，通过 `DIFFUSION_REQUEST_TIMEOUT` +
  `scripts/lib/timeout_hook/sitecustomize.py` 给 benchmark 客户端的 aiohttp
  `ClientSession` 设置总超时）、`request_s_overrides`（按负载名覆盖；2048x2048 负载
  默认给 1800 秒，其余 900 秒）以及 `run_s`（整次 pytest 运行的外层超时，默认
  28800 秒 = 8 小时）。同一档位一次跑多个负载时取该批负载的最大请求超时。`run_campaign.sh`
  用 `timeout -k 30 <run_s>` 包裹 pytest（不带 `--foreground`，超时信号发给整个进程
  组），超时后杀掉 pytest 及其服务子进程并把 summary 记为失败（日志含 timeout）。
- runner 补丁基于旧 `qwen21-npu-perf-v034` 补丁，**不再与其逐字节一致**；在旧补丁
  基础上增加了：离线模式下 `_resolve_offline_model` 把 `serve_args` 的 `revision`
  传给 `snapshot_download(model, revision=..., local_files_only=True)`（解析到
  `snapshots/<revision>`；`repo_id/subfolder` 分支同样传 `revision`）；服务启动失败/等待端口超时或 fixture `__enter__` 抛异常
  时清理服务子进程树，避免遗留 vLLM 进程占用 NPU；启动服务子进程时从子进程环境
  去掉 timeout hook 目录（`PYTHONPATH` 中对应段）和 `DIFFUSION_REQUEST_TIMEOUT`。
- 每次运行使用唯一的 `run_id`，runner 原始 JSON 和客户端日志写入
  `results/<machine>/raw/<run_id>/`；`summarize_run` 只读取这次运行的 raw 子目录，
  本次没有新记录就写失败 summary，不会复用旧 raw。summary 以 `run_id` 记录来源，
  并写入按 `run_kind` 分 payload 的 `campaign_digest`：
    - latency digest：`run_kind`、模型（`hf_id`、`revision`，以及非空时的
    `local_path`）、`task`、`endpoint`、`image.tag`、`generation` 全部字段、profile
    （名字、`serve_args`、`device_count`）、workload 中影响时延的字段（`dataset`、
    `width`、`height`、`condition_images`、`num_prompts`、`warmup_requests`、
    `max_concurrency`）；**不含 `memory_run`**；
    - memory digest：`run_kind`、同样的模型/`task`/`endpoint`/`image.tag`/`generation`/
    profile 字段、workload 身份（`name`、`dataset`、`width`、`height`、
    `condition_images`、`max_concurrency`）以及 `memory_run`（`num_prompts`、
    `warmup_requests`）；**不含 latency 的 `num_prompts`/`warmup_requests`**。
  `plan` 判成功与 `fill_recipe` 取值都要求 digest 一致，不一致视为缺失/pending。
  修改 `campaign.json` 中某类参数只会让该类 summary 失效（latency 与 memory 分开）：
  例如只改 `memory_run` 不影响 latency summary，改 `memory_run`/latency 采样数只影响
  各自类别；改模型（含 `local_path`）、`generation`、`image.tag`、task/endpoint 或
  profile 参数会让两类 summary 都失效。
- `run_campaign.sh` 的失败汇总 `refresh_failures` 只统计当前 `campaign.json` 中存在的
  `(run_kind, profile, workload)` 且 `campaign_digest` 与当前配置一致的失败 summary；
  旧配置（digest 不符）或缺少 `campaign_digest` 的失败 summary 会被忽略，不计入
  `failures.json` 和失败计数。刷新命令失败或计数无法解析时也会让脚本失败，
  不会被吞掉。

## 方案 B 数据口径、recipe 回填与 evidence

- **True CFG**：`generation.negative_prompt` 接受 `null` 或任意字符串；纯空格 `" "` 不会被
  strip/拒绝，`generation_extra_body` 会原样输出 `"negative_prompt": " "`，使
  `QwenImagePipeline` / `QwenImageEditPlusPipeline` 的 `do_true_cfg` 生效。
- **Warmup**：`generation.warmup_num_inference_steps` 可选，缺省为 `2`，若提供必须是
  >=1 的整数（拒绝 bool）；`make_config.py` 对 latency/memory/smoke 的每个 workload
  都显式写入 `warmup-num-inference-steps`，measured requests 仍使用 `generation.steps`。
- **VAE tiling**：所有 profile 的 `serve_args` 可选布尔键 `vae-use-tiling`；两包均对
  TP1/TP2/SP2/SP4 统一设为 `true`，`false` 也通过校验，非 bool 拒绝。
- **运行超时**：`timeouts.run_s` 默认 28800 秒（8 小时），为开启 true CFG 后的长耗时
  TP1 运行留出余量；`server_start_s`、`request_s` 与 `request_s_overrides` 不变。
- **样图与 evidence**：`sample_workloads` 覆盖全部 workload；`max_samples_per_cell` 可选，
  省略或 `null` 表示保留全部样图，设置时必须为 >=1 的整数（拒绝 bool）。`make_evidence`
  打包 `samples/` 时按 `<profile>/<workload>` 目录内文件名排序，只复制前
  `max_samples_per_cell` 个文件，不删除本地原文件；`manifest.json` 的 `matrix` 记录
  `sample_workloads` 与 `max_samples_per_cell`。当前配置设为 `1`，即每个成功单元格
  保留 1 张代表性 PNG，实现矩阵 100% 覆盖并控制 evidence 体积。
- **Workload label**：workload 可选非空字符串 `label`；recipe 的时延表 Workload 列与
  Peak HBM 表 Resolution 列优先显示 label，未提供时回退 `{width}x{height}`（edit 任务
  带 `, N img`）。
- **Recipe 渲染**：`fill_recipe` 只回填 3 个区块：`software-env`、`<task>-latency`、
  `peak-hbm`（不再有重复的 `measured-env`）。所有区块均为标准 Markdown 管道表格（不再
  输出 HTML `<table>/<tr>/<td>/<p>`）：
    - `software-env` 行依次为 Hardware、Image（`tag (digest)`）、OS、Python、
    vLLM / vLLM-Ascend、vLLM-Omni（version/tag/commit）、Runtime（CANN、torch_npu、
    PyTorch，`triton_ascend` 非空时一并展示）、Driver、Environment（公开白名单变量）、
    Measured at（最晚成功 summary 时间戳；无 UTC/Z 时追加 `UTC`）。
    - `<task>-latency` 列头为 `Model | Workload | Steps | <profiles...> | SP4 vs TP1`
    （仅当 `tp1` 与 `sp4` 都在 profiles 中时增加加速比列，值为 `TP1 median / SP4 median`
    并格式化为 `2.48x`；任一缺失为 `—`）；数值列右对齐（Markdown `---:`）。
    - `peak-hbm` 列头为 `Model | Task | Parallelism | Resolution | NPU dies | Peak HBM/die`。
    - 缺失单元格提示为纯 Markdown 段落（空一行后 `Missing cells: ...`）；OOM 原因对启用
    `vae-use-tiling` 的 profile 仅显示 `OOM`，对未启用者：`sp*` 显示
    `OOM (SP does not shard weights; default untiled VAE)`，`tp*` 显示
    `OOM (default untiled VAE)`。
- **UTC 时间戳**：`run_campaign.sh` 的 `TS` 与 `start_npu_sampler` 均使用 `date -u`，
  summary timestamp / `Measured at` 在任意容器时区下均为 UTC；渲染时对无 UTC/Z 后缀的
  `Measured at` 追加 `UTC`。
- **环境采集**：`environment.json` 新增 `python`（`platform.python_version()`）与
  `triton_ascend`（优先 `importlib.metadata.version('triton-ascend')`，回退模块
  `__version__`）。

## 预计耗时与裁剪矩阵

- 全量（4 档时延 + 显存）预计约 **2–4 小时/模型**（方案 1a 缩时：latency 每负载 N=5、
  `memory_run` 每次 1 个 measured request；服务启动/加载开销不变。取决于 A3 实测单请求
  时延、共享盘加载和队列等待；2048x2048 时延与 50/40 步长是主要耗时，本地无法预估更精确值，
  以真机计时为准）。仅时延（`--skip-memory`）会省去 8 次冷启动服务和显存采样；
  仅重跑失败负载会明显更快。`--smoke` 忽略 `--only`/`--force`/`--skip-memory`。
- 裁剪矩阵只需编辑本包 `campaign.json`（改前备份或提交回分支）：
    - 删减 `workloads` 中的工作负载（例如临时去掉 2048x2048 或某些分辨率）→ 时延
    运行与对应 `memory_table` 行都会减少；`memory_table` 中的名字必须仍在
    `workloads` 里；
    - 删减 `memory_table` → 只减少单独显存运行（以及显存表行）；
    - 删减 `profiles` 中的档位（保留的档位仍需满足固定 `serve_args` 定义）→ 同时
    减少时延与显存服务启动；时延表与显存表的列/行按 `campaign["profiles"]` 的成员
    和顺序渲染；也可以在命令行用 `--profiles tp1,sp4` 不落盘地选择；
    - 修改 `timeouts` / `memory_run` 可调整等待、外层运行超时与显存采样请求数；
    - 只重跑指定负载：在包目录下执行
    `bash scripts/run_campaign.sh --profile sp2 --only <负载名>`
    （`--only` 可重复/逗号分隔；加 `--force` 强制重跑成功负载）。

## 失败了怎么看

- 某个负载/阶段失败不会吞掉：记录到 `results/<machine>/failures.json`（包含
  `run_kind`、`profile`、`workload`、`reason`、`timestamp`、summary 路径），
  `run_campaign.sh` / `run_all.sh` 退出码非零，并继续跑后续可执行的负载/档位。
- 查看完整日志：`results/<machine>/logs/run_<run_kind>_<profile>_..._<stamp>.log`；
  客户端日志在 `results/<machine>/raw/<run_id>/logs/`；`OmniTiming` 提取在
  `results/<machine>/timings/`；npu-smi 前后快照与采样在 `results/<machine>/npu/`。
- 常见原因：显存不足（OOM，看 npu 采样和日志）、服务启动或请求超时（timeout，
  可调大 `timeouts`）、外层运行超时（看日志中的 outer timeout 与 `timeouts.run_s`）、
  共享卡被占用（换 `DEVICES` 后只重跑失败负载）。
- 续跑：直接重跑同一条 `run_all.sh`（或 `run_campaign.sh --profile ...`）。
    - 时延按档位内负载粒度续跑：已有成功且 `campaign_digest` 一致的 summary 的负载
    跳过；若某档位有缺失/失败或 digest 不一致，只用剩余负载起一次服务补跑；
    - 显存按单次运行续跑：已有成功且 digest 一致的
    `summaries/memory/<profile>/<workload>.json` 的跳过；失败、缺失或 digest 不一致
    的重新单独起服务；
    - `--force` 强制重跑（若本次失败只写失败 summary，不会保留旧成功）；`--only` 只选
    指定负载；修好后重新执行 `python scripts/fill_recipe.py` 即可幂等回填（`--check`
    可只检查标记和哪些区块还没有数据，不写文件）。

## 产物位置

- `results/<machine>/environment.json`：硬件/镜像 tag 与可拉取 digest
  （`RepoDigests`）、OS、Python、CANN、torch_npu、PyTorch、triton_ascend（非空时）、
  vLLM、vLLM-Ascend、运行时
  `vllm_omni` 原始版本/commit/tag、脚本仓库检出 commit
  （`campaign_checkout_commit`）、`runner_vllm_omni: {file, checkout_commit}`（从
  `REPO_DIR` 探测 pytest/runner 进程会导入的 `vllm_omni.__file__` 与脚本 checkout
  HEAD，仅记录事实）、驱动版本、公开运行时环境变量、输入文件 SHA256
  校验、HF 缓存快照目录及 revision 核对结果。运行时 `vllm_omni` 指纹探测从
  checkout 之外的临时目录执行（避免工作区源码遮蔽镜像安装包）；若 `vllm_omni_version`
  是 `0.34.0+...`/`0.34.0.postN` 变体，`collect_env.sh` 会打印 `WARNING` 且
  `environment.json` 保留原始版本字符串。若本次 setup 确实执行了 editable 安装，
  会记 `installed_by_setup: true`，否则为 `false`（post-install 探测失败时也为
  `false`）。环境画像只记录公开白名单变量
  `VLLM_WORKER_MULTIPROC_METHOD`、`PYTORCH_NPU_ALLOC_CONF` 的值；`HF_ENDPOINT`、
  `HF_HOME`、`HF_HUB_CACHE`、`HUGGINGFACE_HUB_CACHE`、`REPO_DIR`、`MACHINE`、
  `ASCEND_RT_VISIBLE_DEVICES` 等内部变量的值不会写入，只在
  `env_omitted_keys` 记录被省略的键名。运行时 `vllm-omni tag` 只在 git 精确匹配
  tag 时填写，否则为 `untagged`；commit 依次取安装目录向上 git HEAD、
  `direct_url.json` 的 `vcs_info.commit_id`、`_version.py`，都没有则 `not determined`。
- `results/<machine>/configs/`：每个档位完整时延配置、`runs/` 下实际运行配置、
  `smoke.json`。
- `results/<machine>/summaries/latency/<profile>/<workload>.json` 与
  `results/<machine>/summaries/memory/<profile>/<workload>.json`：每个负载的汇总
  JSON（中位数/P95/P99、成功/失败请求数、每个 die 的显存峰值与均值 GB、时间戳、
  git SHA、模型 revision、`campaign_digest`、`run_id`、步数、CFG、宽高、条件图数、
  `run_kind`、artifacts 路径）。
- `results/<machine>/raw/<run_id>/`、`logs/`、`npu/`、`timings/`、`samples/`、
  `smoke/`：runner 原始 JSON 与客户端日志、日志、采样、样图与冒烟证据。
- `evidence-<slug>-<日期>.tar.gz(.sha256)`：给审核人的 evidence 包，含
  `manifest.json`（git SHA、镜像 digest、模型 revision、矩阵、timeouts、
  memory_run、全部文件 SHA256 清单）、环境信息、配置、原始结果、日志、npu-smi
  采样/快照、样图、输入文件及 SHA256SUMS、回填后的 `recipe.md` 快照。
- recipe 的 `Measured environment` 表：`vllm-omni tag`/`commit` 列取运行时安装包
  指纹；`Measured at` 取本次回填使用的成功 summary 中最晚的测量时间戳（不是
  `collect_env.sh` 的采集时间）。`Environment` 行只渲染上述两个公开白名单变量。

## 已知行为与限制

- **运行时 vllm_omni 导入路径（事实记录，不改 runner 行为）**：
    - **pytest / runner 进程**：`run_campaign.sh` 的 `run_pytest_config` 在 `cd REPO_DIR`
    后以 `python -m pytest tests/dfx/perf/scripts/run_diffusion_benchmark.py ...` 启动，
    `python -m` 会把当前目录 `REPO_DIR` 放到 `sys.path[0]`；仓库根存在工作区
    `vllm_omni/` 源码包。pytest 导入 runner 时会导入 `tests.dfx.conftest` →
    `tests.helpers.runtime`，后者在模块顶层 `from vllm_omni.config.stage_config ...`
    与 `from vllm_omni.outputs ...`，runner 的 `_resolve_offline_model` 也在此进程内
    导入 `vllm_omni.transformers_utils.repo_utils.hf_api`；因此 **pytest/runner 进程会
    命中工作区 `${REPO_DIR}/vllm_omni` 源码，而不是镜像里安装的包**。工作区源码若未
    生成 `_version.py`，进程内 `vllm_omni.version` 会回退 `dev` 并可能打印
    RuntimeWarning（当前脚本分支的 `vllm_omni/` 源码与 v0.34.0 相同，功能路径一致；
    若以后脚本分支修改 `vllm_omni/` 源码，pytest/runner 与镜像服务可能版本分叉）。
    `environment.json` 的 `runner_vllm_omni: {file, checkout_commit}` 记录这项事实
    （从 `REPO_DIR` 探测到的 `vllm_omni.__file__` 与脚本 checkout HEAD），不改变
    runner 行为。
    - **benchmark 客户端子进程**：runner 用 `sys.executable -u <REPO_DIR>/benchmarks/diffusion/diffusion_benchmark_serving.py`
    启动，`cwd=DIFFUSION_BENCHMARK_CWD=REPO_DIR/tests`；脚本方式下 `sys.path[0]` 是
    脚本所在目录 `REPO_DIR/benchmarks/diffusion`（不是 `REPO_DIR` 也不是 `cwd`），
    继承的 `PYTHONPATH` 只有 timeout hook 目录与测试包 `scripts/` 目录；
    `diffusion_benchmark_serving.py`/`backends.py` 不导入 `vllm_omni`，因此该子进程
    **不导入 `vllm_omni`（既不命中工作区源码也不命中镜像安装）**。
    - **`vllm serve` 服务子进程**：runner 以 `[sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", ...]`
    启动，`cwd=REPO_DIR/tests`，环境由 `_service_subprocess_env` 传入（去掉 timeout
    hook 目录/`DIFFUSION_REQUEST_TIMEOUT`，保留测试包 `scripts/` 的 `PYTHONPATH`，
    不含 `REPO_DIR`）；`python -m` 的 `sys.path[0]` 是 `REPO_DIR/tests`（该目录下没有
    顶层 `vllm_omni` 包），所以服务子进程 **导入镜像里安装的 `vllm_omni`**（如镜像的
    editable `/vllm-workspace/vllm-omni` 或 site-packages），不导入工作区源码。
    - 影响说明：pytest/runner 进程命中工作区源码是当前 runner 启动方式的结果；本轮按要求
    只记录事实、不改 runner 行为。`setup_env.sh` 与 `environment.json` 的运行时指纹
    探测均已改到 checkout 之外执行，保证 setup 版本判断与回填的 `vllm-omni tag/commit`
    反映镜像安装的运行时包。
- **shellcheck**：当前本机环境没有系统 `shellcheck` 二进制，提交时只能跳过
  `Lint shell scripts` 这一个 hook（其余 pre-commit hooks 全部通过）；按约定不安装
  任何依赖、不做其他绕过。`.sh` 已用 `bash -n` 做过语法检查。请在具备 shellcheck
  的环境复核。
- 只能在真实 A3 上验证的部分：`docker run` / `REPO_DIR` 挂载与镜像 RepoDigests
  采集、容器内 `vllm_omni` 安装与依赖、HF 缓存 revision 快照与下载、`npu-smi`
  真实输出格式与解析、`vllm serve --revision ... --enforce-eager --trust-remote-code`
  以及 TP/Ulysses 启动参数、`/v1/images/generations` 与 `/v1/images/edits` 请求字段
  （包括 `true_cfg_scale=4.0` 与 edit 同时传 `guidance_scale=1.0`）、`DIFFUSION_REUSE_SERVER`
  的真实复用行为、外层 `timeout` 杀进程组、服务启动失败清理、`timeout_hook/sitecustomize.py`
  在真实 aiohttp 下的单次请求超时行为、以及全部耗时与显存数据。
- **已知行为（Edit 请求）**：benchmark 客户端对 `/v1/images/edits` 默认使用
  `--bot-task think`，因此每个 edit 请求会携带 `bot_task=think` 表单字段（该字段不在
  `campaign.json` 中配置）；本轮不改变这一行为，仅在此说明。
- `run_all.sh` 失败后仍继续 `fill_recipe.py`/`make_evidence.sh` 并保留最早的非零
  退出码；这是有意行为，便于保留部分结果与 evidence。
- 测试输入 prompts / ref1..3 图片复用自旧 Qwen-Image-2.1 资产（ref 图 1024x1024，
  t2i 20 条 seed 42–61，edit1/2/3 分别为 1/2/3 张条件图清单），公开仓库不含内部
  prompt 时以此为准；如需替换素材请同步更新 `inputs/assets/SHA256SUMS.txt`。
- `collect_env.sh` 在开始采集时缺少 revision 快照只告警继续；冒烟后
  `run_all.sh` 会强制要求 revision 已核对，否则在全量前失败退出。
- 2512 包保留了未使用的 `ref1..3.png` 并纳入输入 SHA256 清单，保持两包目录结构一致。
