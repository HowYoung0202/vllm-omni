# 运行产物说明

本目录由 `scripts/run_campaign.sh` / `scripts/run_all.sh` 在 A3 机器上生成，按机器名 `MACHINE`（默认 `a3`）隔离：

```text
results/<machine>/
  environment.json                  collect_env.sh 生成的环境指纹（含输入 SHA256 校验、公开环境变量白名单、installed_by_setup 标记、runner_vllm_omni 与模型快照核对）
  failures.json                     当前仍失败/未通过的负载清单（只含当前 campaign 的 run_kind/profile/workload 且 campaign_digest 匹配；过期/缺 digest 的失败 summary 忽略）
  configs/
    tp1.json tp2.json sp2.json sp4.json       每个档位的完整时延 runner 配置（全部负载共享一个服务）
    smoke.json                                冒烟配置
    runs/
      latency__<profile>.json                 该档位实际执行的时延配置（首次为全部负载，续跑只含缺失/失败/digest 失效负载）
      memory__<profile>__<workload>.json      单次显存运行配置（一个负载、新起服务）
  summaries/
    latency/<profile>/<workload>.json         时延汇总 JSON（fill_recipe.py 时延表的数据来源，只读它；含 campaign_digest/run_id）
    memory/<profile>/<workload>.json          显存汇总 JSON（fill_recipe.py 显存表的数据来源，只读它；含 campaign_digest/run_id）
  raw/<run_id>/                              runner 原始 JSON 与客户端日志（raw/<run_id>/logs/），每次运行独立子目录
  logs/run_<run_kind>_<profile>_..._<stamp>.log   每次运行的完整 pytest/服务日志
  npu/                                        npu-smi 运行前快照、运行中采样、运行后快照
  timings/omni_timing_<run_kind>_<profile>_..._<stamp>.txt  从运行日志提取的 OmniTiming 行
  samples/<profile>/<workload>/               时延阶段保存的样图（由 campaign.json 的 sample_workloads 指定）
  smoke/                                      冒烟运行的 raw/logs/npu/timings/summaries/samples（不计入 recipe 回填）
```

`run_kind` 取值为 `latency`、`memory` 或 `smoke`。时延阶段每个档位只调用一次 runner（同一服务复用于该档位全部负载）；显存阶段对 `campaign.json` 的 `memory_table` 每个「档位 × 负载」单独起服务，使用 `memory_run` 的请求数（默认 1 预热 + 2 请求），其 summary 只进入 `summaries/memory/`，不会被时延阶段复用服务的显存污染。显存峰值只取运行期间的 `npu-smi` 采样；缺少采样或采样不完整时 summary 记为失败且峰值留空，不会用 before/after 快照补值。

每次运行使用唯一 `run_id`，raw 写入 `raw/<run_id>/`；`summarize_run` 只读取本次运行的子目录，没有新记录就写失败 summary，不会复用旧 raw。summary 中的 `campaign_digest` 覆盖模型与生成参数、profile/serve_args、workload、run_kind 和 `memory_run`；续跑判断和 `fill_recipe.py` 取值都要求 digest 与当前 `campaign.json` 一致，不一致按缺失处理。修改 `campaign.json` 后旧 summary 会自动失效。

默认 `.gitignore` 只保留 `results/<machine>/environment.json`、`results/<machine>/summaries/**/*.json` 和 `results/<machine>/failures.json` 会被带回仓库；原始 JSON、日志、采样、样图和 evidence 包留在机器上，供 `make_evidence.sh` 打包。

续跑规则：`run_campaign.sh` 默认跳过成功且 digest 一致的 summary——时延阶段按档位内负载判断，某档位只把缺失/失败/digest 不一致的负载放进一次 runner 调用；显存阶段按单次运行判断。加 `--force` 才重跑成功记录；`--skip-memory` 跳过显存阶段。`failures.json` 刷新失败或计数异常会让脚本非零退出。

回填 recipe：

```bash
python scripts/fill_recipe.py --machine a3          # 只读 summaries/latency、summaries/memory 与 environment.json
python scripts/fill_recipe.py --check               # 只检查标记完整性并报告哪些区块尚无数据，不写文件
```
