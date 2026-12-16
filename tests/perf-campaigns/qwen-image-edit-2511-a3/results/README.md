# 运行产物说明

本目录由 `scripts/run_campaign.sh` / `scripts/run_all.sh` 在 A3 机器上生成，目录按机器名 `MACHINE`（默认 `a3`）隔离：

```text
results/<machine>/
  environment.json                  collect_env.sh 生成的环境指纹（含输入 SHA256 校验与模型快照核对）
  failures.json                     当前仍失败/未通过的负载清单（成功为空列表 []）
  configs/
    tp1.json tp2.json sp2.json sp4.json       每个档位的完整 runner 配置
    smoke.json                                冒烟配置
    runs/<profile>__<workload>.json           每次负载运行实际使用的 runner 配置
  summaries/<profile>/<workload>.json         每个负载运行结束后的汇总 JSON（fill_recipe.py 唯一数据来源）
  raw/                                        runner 原始 JSON 与客户端日志（raw/logs/）
  logs/run_<profile>_<workload>_<stamp>.log  每次运行的完整 pytest/服务日志
  npu/                                        npu-smi 运行前快照、运行中采样、运行后快照
  timings/omni_timing_<profile>_<workload>_<stamp>.txt  从运行日志提取的 OmniTiming 行
  samples/<profile>/<workload>/               保存的样图（由 campaign.json 的 sample_workloads 指定）
  smoke/                                      冒烟运行的 raw/logs/npu/summaries/samples（不计入 recipe 回填）
```

默认 `.gitignore` 只保留 `results/<machine>/environment.json`、`results/<machine>/summaries/**/*.json` 和 `results/<machine>/failures.json` 会被带回仓库；原始 JSON、日志、采样、样图和 evidence 包留在机器上，供 `make_evidence.sh` 打包。

续跑规则：`run_campaign.sh` 默认跳过 `summaries/<profile>/<workload>.json` 中 `status == "success"` 且 `completed > 0`、`failed == 0` 的负载；加 `--force` 才重跑。

回填 recipe：

```bash
python scripts/fill_recipe.py --machine a3          # 只读 results/<machine>/summaries 与 environment.json
python scripts/fill_recipe.py --check               # 只检查标记完整性并报告哪些区块尚无数据，不写文件
```
