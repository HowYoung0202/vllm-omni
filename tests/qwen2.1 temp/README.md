# tests/qwen2.1 temp — Qwen-Image-2.1 NPU 性能测试包

在 **A3** 远程昇腾机器上，用 **vllm-omni v0.34.0** 容器测
`Qwen-Image-2.1` 与 `Qwen-Image-2.1-Turbo` 的文生图、多图编辑性能。
输入固定（本目录预置的图片与 prompts）；测试计划与测试结果合并在
[docs/TEST_REPORT.zh.md](docs/TEST_REPORT.zh.md) / [docs/TEST_REPORT.en.md](docs/TEST_REPORT.en.md) 中，A3 × base/turbo × tp1/tp2/sp2/sp4 可横向对比。

## 文档

- [docs/TEST_REPORT.zh.md](docs/TEST_REPORT.zh.md) / [docs/TEST_REPORT.en.md](docs/TEST_REPORT.en.md)
  — **测试计划 + 测试报告（一份文档）**中/英文版。第一部分为计划，
  第二部分由 `fill_report.py` 从原始结果自动生成，勿手改数字
- [results/README.md](results/README.md) — 结果目录结构与回传方式
- 发布约定：`docs/TEST_REPORT.*.md` 迁入仓库 `docs/recipes/Qwen/`；其余测试包文件
  （脚本、素材、prompts、configs、results）不随仓库同步
- 参考 recipe：`recipes/Qwen/Qwen-Image-2.1-NPU.md`

## 快速开始

```bash
# 宿主机
MACHINE=a3 bash "tests/qwen2.1 temp/scripts/run_container.sh"
docker exec -it qwen21-perf-a3 bash

# 容器内
cd /data/vllm-omni
bash "tests/qwen2.1 temp/scripts/setup_env.sh"
bash "tests/qwen2.1 temp/scripts/collect_env.sh"

# 单卡矩阵，再 4 卡 Ulysses（必跑）
bash "tests/qwen2.1 temp/scripts/run_campaign.sh"
PARALLELISM=sp4 DEVICES=0,1,2,3 bash "tests/qwen2.1 temp/scripts/run_campaign.sh"
# 2 卡：张量并行（tp2）与序列并行（sp2）
PARALLELISM=tp2 DEVICES=0,1 bash "tests/qwen2.1 temp/scripts/run_campaign.sh"
PARALLELISM=sp2 DEVICES=0,1 bash "tests/qwen2.1 temp/scripts/run_campaign.sh"

# 回填报告（两台机器结果回传后一起执行）
python "tests/qwen2.1 temp/scripts/fill_report.py" --machines a3
```

常用参数：`MACHINE`、`PARALLELISM=tp1|sp4|sp2`、`DEVICES=0,1,...`、
`MODELS=base,turbo`、`TASKS=t2i,edit`、`RUN_CONCURRENCY=1`。详见 docs/TEST_REPORT 第一部分 §5。

整队执行（base 全部档位跑完再跑 turbo，最后自动回填报告）：

```bash
tmux new -s perf
bash "tests/qwen2.1 temp/scripts/run_all_phases.sh"
# 档位：PHASES=tp1,tp2,sp2,sp4 RUN_CONCURRENCY=1 bash .../run_all_phases.sh
```

## 目录

```text
README.md                 本文件
docs/
  TEST_REPORT.zh.md       测试计划+报告·中文（第二部分自动生成）
  TEST_REPORT.en.md       Test plan + report, English (Part 2 auto-generated)
assets/
  ref1.png … ref4.png     预置条件图（多图编辑）
  SHA256SUMS.txt          图片与 prompts 的指纹（跑前校验）
prompts/
  t2i.jsonl               20 条文生图固定 prompt（seed 42–61）
  edit1…edit4.jsonl       多图编辑阶梯 1/2/3/4 张（已绑定 image_paths）
  anchor_teapot.jsonl     recipe 对齐锚点
configs/
  tp1.json tp2.json sp2.json sp4.json      并行档位默认导出（make_config.py 可重生成）
  tp1_concurrency.json                     并发扫描
scripts/
  run_container.sh        宿主机起容器（A3、卡数）
  setup_env.sh            容器内安装 v0.34.0 + 客户端依赖
  collect_env.sh          软硬件指纹 + npu-smi 快照
  make_config.py          按设备/并行/模型/任务生成 runner 配置
  run_campaign.sh         跑矩阵并收日志（设备号、模型、任务可配）
  run_all_phases.sh       按模型/档位顺序排队执行全部 phase 并回填报告
  save_t2i_samples.sh     按需生成 t2i.jsonl 的少量文生图样图（sanity check）
  fill_report.py          原始结果 -> docs/TEST_REPORT.{zh,en}.md
  templates/plan.{zh,en}.md  合并文档第一部分（计划）的静态模板
results/                  每台机器的原始结果、日志、样图、环境指纹
```

### 运行时开关（perf runner）

- `DIFFUSION_REUSE_SERVER=1`（默认）：同一 `test_name` 只启动一次服务，所有负载复用；
  设为 `0` 可恢复“每个负载重启服务”的旧行为。
- `DIFFUSION_SERVER_TIMEOUT`：服务启动等待秒数（默认 1200），SFS 加载慢时调大。

## 三个设计要点

1. **输入固定**：全部用 `custom` JSONL + 预置 PNG，逐行固定 seed；编辑阶梯
   1/2/3/4 张为 `ref1..refN` 嵌套子集，只改条件图数。
2. **矩阵同构**：两台机器由同一个 `make_config.py` 生成配置，设备号/并行度
   只是启动参数，不改变负载定义。
3. **结果可回填**：`run_campaign.sh` 写原始 JSON 与日志，`fill_report.py`
   幂等重建 `docs/TEST_REPORT.zh.md` 与 `docs/TEST_REPORT.en.md`（计划+结果一份文档，
   含缺失/失败单元格清单），跑完即得对比表。
