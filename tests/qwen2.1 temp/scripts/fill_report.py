#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fill the combined test plan + report (Chinese + English) from raw results.

Inputs (all under the campaign directory):
  configs/*.json            expected workload matrix (the test plan's source of truth)
  results/<machine>/raw/    diffusion_result_*.json written by the repo runner
  results/<machine>/environment.json   fingerprint written by collect_env.sh

Each output follows the repository recipe structure: the static plan
(Summary / Command / Verification / Notes ... from
`scripts/templates/plan.<lang>.md`) plus a generated `## Benchmarks (measured)`
section. Both
`docs/TEST_REPORT.zh.md` and `docs/TEST_REPORT.en.md` are fully regenerated on
every run, so the script is idempotent: rerun it after each machine finishes
and the A3 numbers land in the same tables in both languages. Only fully
successful records are accepted; missing cells are reported on the console.

Usage (repo root):
  python "tests/qwen2.1 temp/scripts/fill_report.py"            # writes both languages
  python .../fill_report.py --lang zh                            # Chinese only
  python .../fill_report.py --lang en --output /tmp/report.md    # single file
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

# Resolve defaults from this file's location so the script works from any CWD.
CAMPAIGN = Path(__file__).resolve().parent.parent
DEFAULT_CONFIGS = CAMPAIGN / "configs"
DEFAULT_RESULTS = CAMPAIGN / "results"
DEFAULT_REPORT_DIR = CAMPAIGN / "docs"

RUN_NAME_RE = re.compile(r"_((?:tp1|tp2|sp\d+))_(t2i|edit)(?:_2048)?$")

STRINGS: dict[str, dict[str, Any]] = {
    "zh": {
        "doc_title": "# Qwen-Image-2.1 / 2.1-Turbo 性能测试 — Ascend NPU A3",
        "doc_meta": "> 单机 16 卡昇腾 NPU 上文生图与多图编辑的时延、吞吐与伸缩参考 · "
        "实测：A3，vLLM-Omni v0.34.0（报告生成于 {ts}）",
        "benchmarks": "## Benchmarks (measured)",
        "env": "## 实测环境",
        "env_headers": ["机器", "硬件", "镜像", "digest", "vllm-omni tag", "commit", "CANN", "torch_npu", "测量时间"],
        "latency": "## {task}时延 · {par}（秒，中位数）",
        "t2i_latency": "## 文生图时延（秒，中位数）",
        "edit_latency": "## 多图编辑时延（秒，中位数）",
        "model_col": "模型",
        "task_col": "任务",
        "steps_col": "步数",
        "n_col": "N",
        "workload": "负载",
        "ratio_col": "加速比",
        "speedup_suffix": "加速比",
        "ratio": "## base/turbo 加速比（base 中位数 ÷ turbo 中位数，>1 表示 turbo 更快）",
        "par_ratio": "## TP1 ÷ TP2/SP 加速比（>1 表示多卡更快）",
        "config": "配置",
        "sweep": "## 并发扫描（step-execution, 1024×1024）",
        "conc": "并发",
        "qps": "QPS",
        "median_s": "中位(s)",
        "memory": "## 显存占用（npu-smi baseline/peak）",
        "device_col": "设备",
        "evidence_label": "证据标签",
        "par_col": "并行",
        "resolution_col": "分辨率",
        "devices_col": "设备数",
        "avg_baseline": "平均基线 (MB)",
        "avg_peak": "平均峰值 (MB)",
        "avg_delta": "平均增量 (MB)",
        "total_delta": "总增量 (MB)",
        "turbo_missing": "> 尚无 Turbo 显存证据；补采命令见 `scripts/collect_evidence.sh`："
        "`MODEL=$TURBO_MODEL MODEL_NAME=Qwen/Qwen-Image-2.1-Turbo STEPS=8 ...`。",
        "baseline_col": "基线 (MB)",
        "peak_col": "峰值 (MB)",
        "delta_col": "增量 (MB)",
        "detail": "## 明细（全部已完成的单元格）",
        "detail_headers": [
            "机器",
            "模型",
            "并行",
            "任务",
            "负载",
            "N",
            "中位(s)",
            "均值(s)",
            "P95(s)",
            "P99(s)",
            "QPS",
            "峰值显存(MB)",
            "完成",
            "失败",
        ],
        "gaps": "## 缺失与失败单元格",
        "gap_headers": ["机器", "配置", "单元格"],
        "machine_missing": "（整机未回传）",
        "dir_missing": "该机器 results 目录不存在",
        "failed_fmt": "{task} · {workload}（失败 {failed}/{completed}）",
        "gaps_all": "全部预期单元格均已回填。",
        "gaps_note": "> 缺失不等于失败：若为 OOM/超时，请在测试包 `results/<machine>/logs/` 找对应 phase 日志，"
        "并把证据（报错行、`npu-smi` 快照）附到本节。",
        "no_data": "_尚无数据。_",
        "task": {"t2i": "文生图", "i2i": "多图编辑"},
        "failed_cell": "失败",
    },
    "en": {
        "doc_title": "# Qwen-Image-2.1 / 2.1-Turbo performance — Ascend NPU A3",
        "doc_meta": "> Serving latency, throughput, and scaling for text-to-image and multi-image edit "
        "on one 16-card Ascend node · measured on A3 with vLLM-Omni v0.34.0 "
        "(generated {ts})",
        "benchmarks": "## Benchmarks (measured)",
        "env": "## Measured environment",
        "env_headers": [
            "Machine",
            "Hardware",
            "Image",
            "digest",
            "vllm-omni tag",
            "commit",
            "CANN",
            "torch_npu",
            "Measured at",
        ],
        "latency": "## {task} latency · {par} (s, median)",
        "t2i_latency": "## Text-to-image latency (s, median)",
        "edit_latency": "## Multi-image edit latency (s, median)",
        "model_col": "Model",
        "task_col": "Task",
        "steps_col": "Steps",
        "n_col": "N",
        "workload": "Workload",
        "ratio_col": "Speedup",
        "speedup_suffix": "speedup",
        "ratio": "## base/turbo speedup (base median ÷ turbo median; >1 means turbo is faster)",
        "par_ratio": "## TP1 ÷ TP2/SP speedup (>1 means multi-card is faster)",
        "config": "Config",
        "sweep": "## Concurrency sweep (step-execution, 1024×1024)",
        "conc": "Conc.",
        "qps": "QPS",
        "median_s": "median (s)",
        "memory": "## Memory usage (npu-smi baseline/peak)",
        "device_col": "Device",
        "evidence_label": "Evidence label",
        "par_col": "Par.",
        "resolution_col": "Resolution",
        "devices_col": "Devices",
        "avg_baseline": "Avg baseline (MB)",
        "avg_peak": "Avg peak (MB)",
        "avg_delta": "Avg delta (MB)",
        "total_delta": "Total delta (MB)",
        "turbo_missing": "> No Turbo memory evidence yet; collect it with "
        "`scripts/collect_evidence.sh` using "
        "`MODEL=$TURBO_MODEL MODEL_NAME=Qwen/Qwen-Image-2.1-Turbo STEPS=8 ...`.",
        "baseline_col": "Baseline (MB)",
        "peak_col": "Peak (MB)",
        "delta_col": "Delta (MB)",
        "detail": "## Detail (all completed cells)",
        "detail_headers": [
            "Machine",
            "Model",
            "Par.",
            "Task",
            "Workload",
            "N",
            "Median (s)",
            "Mean (s)",
            "P95 (s)",
            "P99 (s)",
            "QPS",
            "Peak mem (MB)",
            "Completed",
            "Failed",
        ],
        "gaps": "## Missing and failed cells",
        "gap_headers": ["Machine", "Config", "Cell"],
        "machine_missing": "(machine not uploaded)",
        "dir_missing": "machine results directory not found",
        "failed_fmt": "{task} · {workload} (failed {failed}/{completed})",
        "gaps_all": "All expected cells are filled.",
        "gaps_note": "> Missing is not the same as failed: for OOM/timeouts, find the phase log under "
        "the test package's `results/<machine>/logs/` and attach the evidence (error lines, "
        "`npu-smi` snapshot) here.",
        "no_data": "_No data yet._",
        "task": {"t2i": "Text-to-image", "i2i": "Multi-image edit"},
        "failed_cell": "Failed",
    },
}


def model_key(model_path: str) -> str:
    return "turbo" if "turbo" in Path(model_path).name.lower() else "base"


def parallelism_of(serve_args: dict) -> str:
    if serve_args.get("step-execution"):
        return "tp1+step_exec"
    if "ulysses-degree" in serve_args:
        return f"sp{serve_args['ulysses-degree']}"
    if "tensor-parallel-size" in serve_args:
        return f"tp{serve_args['tensor-parallel-size']}"
    return "tp1"


def task_of(endpoint: str) -> str:
    return "i2i" if endpoint.rstrip("/").endswith("/v1/images/edits") else "t2i"


def expected_cells(configs_dir: Path, extra_dirs=()) -> dict[tuple[str, str, str], dict]:
    """(model, parallelism, workload) -> metadata, from every config file.

    ``extra_dirs`` carries per-machine configs generated by run_campaign.sh, so
    custom parallelism tiers (e.g. sp3) also become expected cells.
    """
    cells: dict[tuple[str, str, str], dict] = {}
    for directory in [configs_dir, *extra_dirs]:
        if not Path(directory).is_dir():
            continue
        for path in sorted(Path(directory).glob("*.json")):
            for case in json.loads(path.read_text(encoding="utf-8")):
                serve = case["server_params"]["serve_args"]
                par = parallelism_of(serve)
                task = task_of(case["benchmark_endpoint"])
                model = model_key(case["server_params"]["model"])
                for e in case["benchmark_params"]:
                    conc = e.get("max-concurrency")
                    if isinstance(conc, list):
                        for n, c in zip(e.get("num-prompts"), conc):
                            w = f"{e['name']}@c{c}"
                            cells[(model, par, w)] = {
                                "task": task,
                                "n": n,
                                "conc": c,
                                "resolution": f"{e.get('width')}x{e.get('height')}",
                                "steps": e.get("num-inference-steps"),
                            }
                    else:
                        w = e["name"]
                        cells[(model, par, w)] = {
                            "task": task,
                            "n": e.get("num-prompts"),
                            "conc": conc,
                            "resolution": f"{e.get('width')}x{e.get('height')}",
                            "steps": e.get("num-inference-steps"),
                        }
    return cells


def parse_run_name(test_name: str) -> tuple[str, str] | None:
    m = RUN_NAME_RE.search(test_name)
    if not m:
        return None
    par = m.group(1)
    if par.startswith("sp"):
        par = "sp" + par[2:]
    return par, m.group(2)


def flatten(machine: str, rec: dict) -> dict | None:
    test_name = str(rec.get("test_name", ""))
    if test_name.endswith("_step_exec"):
        par = "tp1+step_exec"
    else:
        parsed = parse_run_name(test_name)
        if parsed is None:
            return None
        par = parsed[0]
    params = rec.get("benchmark_params") or {}
    name = str(params.get("name", ""))
    conc = params.get("max-concurrency")
    workload = name
    res = rec.get("result") or {}

    def f(key):
        v = res.get(key)
        return float(v) if isinstance(v, (int, float)) else None

    return {
        "machine": machine,
        "model": model_key(str(rec.get("Model", ""))),
        "par": par,
        "task": "i2i" if str(rec.get("Task")) == "i2i" else "t2i",
        "workload": workload,
        "resolution": (
            f"{params.get('width')}x{params.get('height')}" if params.get("width") and params.get("height") else ""
        ),
        "conc": conc,
        "n": params.get("num-prompts"),
        "steps": params.get("num-inference-steps"),
        "median": f("latency_median"),
        "mean": f("latency_mean"),
        "p95": f("latency_p95"),
        "p99": f("latency_p99"),
        "qps": f("throughput_qps"),
        "peak_mem": f("peak_memory_mb_max"),
        "completed": res.get("completed_requests", rec.get("completed")),
        "failed": res.get("failed_requests", rec.get("failed")),
        "hardware": rec.get("Hardware"),
        "timestamp": rec.get("timestamp"),
        "log": rec.get("log_file"),
    }


def is_valid(row: dict | None) -> bool:
    """Only a fully successful run is accepted as measured data."""
    return row is not None and (row.get("failed") or 0) == 0 and (row.get("completed") or 0) > 0


def load_actual(
    machines: list[str], results_root: Path, expected: dict[tuple[str, str, str], dict]
) -> dict[tuple[str, str, str, str], dict]:
    actual: dict[tuple[str, str, str, str], dict] = {}
    for machine in machines:
        raw = results_root / machine / "raw"
        if not raw.is_dir():
            continue
        for path in sorted(raw.glob("diffusion_result_*.json")):
            for rec in json.loads(path.read_text(encoding="utf-8")):
                row = flatten(machine, rec)
                if row is None:
                    continue
                model, par, workload = row["model"], row["par"], row["workload"]
                if (model, par, workload) in expected:
                    workload = workload
                elif (model, par, f"{workload}@c{row.get('conc')}") in expected:
                    workload = f"{workload}@c{row.get('conc')}"
                else:
                    continue
                # Ignore records collected with a different step count so stale
                # campaigns cannot back-fill cells for the current plan.
                if row.get("steps") != expected[(model, par, workload)].get("steps"):
                    continue
                key = (row["machine"], model, par, workload)
                prev = actual.get(key)
                if prev is None:
                    actual[key] = row
                    continue
                prev_valid = is_valid(prev)
                row_valid = is_valid(row)
                if row_valid != prev_valid:
                    if row_valid:
                        actual[key] = row
                    continue
                if str(row.get("timestamp") or "") >= str(prev.get("timestamp") or ""):
                    actual[key] = row
    return actual


def read_environment(machines: list[str], results_root: Path, actual) -> dict[str, dict]:
    envs = {}
    for machine in machines:
        path = results_root / machine / "environment.json"
        env = {}
        if path.is_file():
            try:
                env = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                env = {}
        hw = next((r["hardware"] for (m, *_rest), r in actual.items() if m == machine and r.get("hardware")), None)
        env.setdefault("machine", machine)
        if hw:
            env.setdefault("hardware_detected", hw)
        envs[machine] = env
    return envs


def fmt_s(v) -> str:
    return "—" if v is None else f"{v:.2f}"


def fmt_q(v) -> str:
    return "—" if v is None else f"{v:.3f}"


def fmt_ratio(a, b) -> str:
    if a is None or b in (None, 0):
        return "—"
    return f"{a / b:.2f}×"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def canonical_order(workloads: set[str]) -> list[str]:
    order_hint = [
        "anchor_1024_teapot",
        "t2i_512_square",
        "t2i_1024_square",
        "t2i_1280x704_banner",
        "t2i_1536_square",
        "edit_1img_1024",
        "edit_2img_1024",
        "edit_3img_1024",
        "edit_4img_1024",
    ]

    def rank(w: str):
        base = w.split("@c")[0]
        if base in order_hint:
            return (0, order_hint.index(base), w)
        conc = re.search(r"@c(\d+)$", w)
        if conc:
            return (1, int(conc.group(1)), w)
        return (2, 0, w)

    return sorted(workloads, key=rank)


def build_results(lang: str, machines: list[str], expected, actual, envs, results_root: Path) -> list[str]:
    """Build Part 2 (results) of the combined document, starting at "### 1."."""
    s = STRINGS[lang]
    task_label = s["task"]
    models = sorted({k[0] for k in expected}, key=lambda m: (m != "base", m))
    par_order = {"tp1": 0, "tp2": 1, "sp2": 2, "sp4": 3, "tp1+step_exec": 9}
    pars = sorted({k[1] for k in expected}, key=lambda p: par_order.get(p, 5))
    tasks = ["t2i", "i2i"]
    multi = len(machines) > 1

    def cell(machine: str, model: str, par: str, workload: str, field: str = "median") -> str:
        row = actual.get((machine, model, par, workload))
        if row is None:
            return "—"
        if not is_valid(row):
            return s["failed_cell"]
        return fmt_s(row[field]) if field in ("median", "mean", "p95", "p99") else str(row.get(field) or "—")

    def load_label(w: str, meta: dict) -> str:
        """Reader-facing load: resolution, plus condition-image count for edits."""
        res = meta.get("resolution", "")
        imgs = re.search(r"edit_([0-9]+)img", w)
        return f"{res}, {imgs.group(1)} img" if imgs else res

    out: list[str] = []

    out.append(s["env"])
    out.append("")
    env_rows = []
    for machine in machines:
        env = envs.get(machine, {})
        env_rows.append(
            [
                machine.upper(),
                str(env.get("hardware_detected") or "—"),
                str(env.get("image") or "—"),
                (str(env.get("image_digest")) if env.get("image_digest") else "—"),
                str(env.get("vllm_omni_tag") or "—"),
                str(env.get("vllm_omni_commit") or "—")[:12] or "—",
                str(env.get("cann_version") or "—"),
                str(env.get("torch_npu") or "—"),
                str(env.get("measured_at") or env.get("collected_at") or "—"),
            ]
        )
    env_headers = s["env_headers"]
    if not multi:
        env_headers = env_headers[1:]
        env_rows = [row[1:] for row in env_rows]
    out.append(md_table(env_headers, env_rows))
    out.append("")

    table_pars = [p for p in pars if p != "tp1+step_exec"]
    if table_pars:
        columns = [(m, p) for p in table_pars for m in (machines if multi else [machines[0]])]
        header = [s["model_col"], s["workload"], s["steps_col"], s["n_col"]] + [
            f"{m.upper()} {p.upper()}" if multi else p.upper() for m, p in columns
        ]
        for task in tasks:
            rows = []
            for model in models:
                workloads = canonical_order(
                    {k[2] for k in expected if k[0] == model and expected[k]["task"] == task and "@c" not in k[2]}
                )
                for w in workloads:
                    # The teapot anchor duplicates the 1024x1024 ladder row
                    # (same resolution and steps); keep one.
                    if w == "anchor_1024_teapot":
                        continue
                    cells = [cell(m, model, p, w) for m, p in columns]
                    if all(c == "—" for c in cells):
                        continue
                    meta: dict[str, Any] = next(
                        (expected[(model, p, w)] for p in table_pars if (model, p, w) in expected),
                        {},
                    )
                    rows.append(
                        [model, load_label(w, meta), str(meta.get("steps") or ""), str(meta.get("n") or "")] + cells
                    )
            out.append(s["t2i_latency"] if task == "t2i" else s["edit_latency"])
            out.append("")
            out.append(md_table(header, rows) if rows else s["no_data"])
            out.append("")

    ratio_pars = [p for p in pars if p != "tp1+step_exec"]
    ratio_columns = [(m, p) for p in ratio_pars for m in (machines if multi else [machines[0]])]
    ratio_header = [s["workload"], s["task_col"]] + [
        f"{m.upper()} {p.upper()} {s['speedup_suffix']}" if multi else f"{p.upper()} {s['speedup_suffix']}"
        for m, p in ratio_columns
    ]
    ratio_rows = []
    for task in tasks:
        workloads = canonical_order(
            {
                k[2]
                for k in expected
                if expected[k]["task"] == task and "@c" not in k[2] and not k[2].startswith("anchor_")
            }
        )
        for w in workloads:
            meta = next((v for k, v in expected.items() if k[2] == w and v["task"] == task), {})
            cells = []
            for m, p in ratio_columns:
                b = actual.get((m, "base", p, w))
                t = actual.get((m, "turbo", p, w))
                b_ok = b if is_valid(b) else None
                t_ok = t if is_valid(t) else None
                cells.append(fmt_ratio(b_ok and b_ok["median"], t_ok and t_ok["median"]))
            if all(c == "—" for c in cells):
                continue
            ratio_rows.append([load_label(w, meta), task_label[task]] + cells)
    out.append(s["ratio"])
    out.append("")
    out.append(md_table(ratio_header, ratio_rows) if ratio_rows else s["no_data"])
    out.append("")

    sp_pars = [p for p in pars if p.startswith("sp") or (p.startswith("tp") and p != "tp1")]
    if sp_pars:
        tp_columns = [(m, p) for p in sp_pars for m in (machines if multi else [machines[0]])]
        tp_header = [s["model_col"], s["task_col"], s["workload"]] + [
            f"{m.upper()} {p.upper()} {s['speedup_suffix']}" if multi else f"{p.upper()} {s['speedup_suffix']}"
            for m, p in tp_columns
        ]
        rows = []
        for model in models:
            for task in tasks:
                workloads = canonical_order(
                    {
                        k[2]
                        for k in expected
                        if k[0] == model
                        and expected[k]["task"] == task
                        and "@c" not in k[2]
                        and not k[2].startswith("anchor_")
                    }
                )
                for w in workloads:
                    meta = next(
                        (expected[(model, p, w)] for p in sp_pars if (model, p, w) in expected),
                        {},
                    )
                    cells = []
                    for m, p in tp_columns:
                        a = actual.get((m, model, "tp1", w))
                        b = actual.get((m, model, p, w))
                        a_ok = a if is_valid(a) else None
                        b_ok = b if is_valid(b) else None
                        cells.append(fmt_ratio(a_ok and a_ok["median"], b_ok and b_ok["median"]))
                    if all(c == "—" for c in cells):
                        continue
                    rows.append([model, task_label[task], load_label(w, meta)] + cells)
        out.append(s["par_ratio"])
        out.append("")
        out.append(md_table(tp_header, rows) if rows else s["no_data"])
        out.append("")

    sweep_workloads = canonical_order({k[2] for k in expected if "@c" in k[2]})
    if sweep_workloads:
        out.append(s["sweep"])
        out.append("")
        out.append(
            md_table(
                [s["conc"]]
                + [f"{m.upper()} {mo} {s['qps']}" for m in machines for mo in models]
                + [f"{m.upper()} {mo} {s['median_s']}" for m in machines for mo in models],
                [
                    [w.split("@c")[1]]
                    + [cell(m, mo, "tp1+step_exec", w, "qps") for m in machines for mo in models]
                    + [cell(m, mo, "tp1+step_exec", w) for m in machines for mo in models]
                    for w in sweep_workloads
                ],
            )
        )
        out.append("")

    evidence_dir = Path(__file__).resolve().parent.parent / "evidence"
    mem_files = [
        path for path in sorted(evidence_dir.glob("npu_mem_*.json")) if not path.name.endswith(".receipt.json")
    ]
    if mem_files:
        out.append(s["memory"])
        out.append("")
        mem_groups: dict[str, dict] = {}
        for path in mem_files:
            label = path.stem[len("npu_mem_") :]
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            values = list(data.values())
            if not values:
                continue

            def avg(key: str) -> int | None:
                nums = [v.get(key) for v in values if isinstance(v.get(key), (int, float))]
                return round(sum(nums) / len(nums)) if nums else None

            par = label.split("_")[0]
            model_key = "turbo" if "turbo" in label else "base"
            task = "i2i" if "edit" in label else "t2i"
            resolution = "1024x1024"
            match = re.search(r"(\d+x\d+)", label)
            if match:
                resolution = match.group(1)
            elif "2048" in label:
                resolution = "2048x2048"
            elif "1536" in label:
                resolution = "1536x1536"
            elif "512" in label:
                resolution = "512x512"
            elif "1280" in label:
                resolution = "1280x704"

            def total(key: str) -> int | None:
                nums = [v.get(key) for v in values if isinstance(v.get(key), (int, float))]
                return round(sum(nums)) if nums else None

            mem_groups[label] = {
                "par": par,
                "model": model_key,
                "task": task,
                "resolution": resolution,
                "devices": len(values),
                "baseline": avg("baseline_mb"),
                "peak": avg("peak_mb"),
                "delta": avg("delta_mb"),
                "total_delta": total("delta_mb"),
            }

        def fmt(v: int | None) -> str:
            return "—" if v is None else str(int(v))

        par_order = {"tp1": 0, "tp2": 1, "sp2": 2, "sp4": 3}
        mem_rows = []
        for label, item in sorted(
            mem_groups.items(),
            key=lambda kv: (
                kv[1]["model"] != "base",
                kv[1]["task"],
                par_order.get(kv[1]["par"], 9),
                kv[1]["resolution"],
            ),
        ):
            mem_task_label = s["task"][item["task"]]
            mem_rows.append(
                [
                    item["par"].upper(),
                    item["model"],
                    mem_task_label,
                    item["resolution"],
                    str(item["devices"]),
                    fmt(item["baseline"]),
                    fmt(item["peak"]),
                    fmt(item["delta"]),
                    fmt(item["total_delta"]),
                ]
            )

        if mem_rows:
            out.append(
                md_table(
                    [
                        s["par_col"],
                        s["model_col"],
                        s["task_col"],
                        s["resolution_col"],
                        s["devices_col"],
                        s["avg_baseline"],
                        s["avg_peak"],
                        s["avg_delta"],
                        s["total_delta"],
                    ],
                    mem_rows,
                )
            )
            out.append("")
            if not any("turbo" in label for label in mem_groups):
                out.append(s["turbo_missing"])
                out.append("")

    out.append(s["detail"])
    out.append("")
    if actual:
        rows = []
        for key in sorted(actual):
            r = actual[key]
            ok = is_valid(r)
            failed = s["failed_cell"]
            rows.append(
                [
                    r["machine"].upper(),
                    r["model"],
                    r["par"],
                    task_label[r["task"]],
                    load_label(r["workload"], {"resolution": r.get("resolution", "")}),
                    str(r["n"]),
                    fmt_s(r["median"]) if ok else failed,
                    fmt_s(r["mean"]) if ok else failed,
                    fmt_s(r["p95"]) if ok else failed,
                    fmt_s(r["p99"]) if ok else failed,
                    fmt_q(r["qps"]) if ok else failed,
                    ("—" if r["peak_mem"] is None else f"{r['peak_mem']:.0f}") if ok else failed,
                    str(r["completed"]),
                    str(r["failed"]),
                ]
            )
        detail_headers = s["detail_headers"]
        if not multi:
            detail_headers = detail_headers[1:]
            rows = [row[1:] for row in rows]
        out.append(md_table(detail_headers, rows))
    else:
        out.append(s["no_data"])
    out.append("")

    missing = []
    for machine in machines:
        if not (results_root / machine / "raw").is_dir():
            missing.append([machine.upper(), s["machine_missing"], s["dir_missing"]])
            continue
        for (model, par, workload), meta in sorted(expected.items()):
            row = actual.get((machine, model, par, workload))
            label = f"{task_label[meta['task']]} · {workload}"
            if row is None:
                missing.append([machine.upper(), f"{model} · {par}", label])
            elif (row.get("failed") or 0) > 0 or (row.get("completed") or 0) == 0:
                missing.append(
                    [
                        machine.upper(),
                        f"{model} · {par}",
                        s["failed_fmt"].format(
                            task=task_label[meta["task"]],
                            workload=workload,
                            failed=row.get("failed"),
                            completed=row.get("completed"),
                        ),
                    ]
                )
    if missing:
        print(f"[report] missing/failed cells: {len(missing)}")
    # Results sit under "## Benchmarks (measured)", so their sections are level 3.
    return [("### " + line[3:]) if line.startswith("## ") else line for line in out]


def load_plan(lang: str) -> str:
    path = Path(__file__).resolve().parent / "templates" / f"plan.{lang}.md"
    if not path.is_file():
        raise SystemExit(f"plan template not found: {path}")
    return path.read_text(encoding="utf-8").rstrip()


def load_intro(lang: str) -> str:
    path = Path(__file__).resolve().parent / "templates" / f"benchmarks_intro.{lang}.md"
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def build_document(lang: str, machines: list[str], expected, actual, envs, results_root: Path) -> list[str]:
    """Compose the single combined document: plan (static) + results (generated)."""
    s = STRINGS[lang]
    template = load_plan(lang)
    head, marker, tail = template.partition("<!-- BENCHMARKS -->")
    if not marker:
        raise SystemExit("plan template is missing the <!-- BENCHMARKS --> marker")
    lines = [
        s["doc_title"],
        "",
        s["doc_meta"].format(ts=datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "",
        head.rstrip(),
        "",
        s["benchmarks"],
        "",
    ]
    intro = load_intro(lang)
    if intro:
        lines.extend([intro, ""])
    lines.extend(build_results(lang, machines, expected, actual, envs, results_root))
    if tail.strip():
        lines.extend(["", tail.strip()])
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs-dir", type=Path, default=DEFAULT_CONFIGS)
    ap.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    ap.add_argument("--lang", choices=["zh", "en", "both"], default="both")
    ap.add_argument("--output", type=Path, help="single output file (with --lang zh|en)")
    ap.add_argument("--machines", default="a3")
    args = ap.parse_args()

    machines = [m.strip().lower() for m in args.machines.split(",") if m.strip()]
    machine_configs = [args.results_root / m / "configs" for m in machines]
    expected = expected_cells(args.configs_dir, machine_configs)
    actual = load_actual(machines, args.results_root, expected)
    actual = {key: row for key, row in actual.items() if (key[1], key[2], key[3]) in expected}
    envs = read_environment(machines, args.results_root, actual)

    langs = ["zh", "en"] if args.lang == "both" else [args.lang]
    if args.output and len(langs) != 1:
        raise SystemExit("--output requires --lang zh|en (both languages write two files)")

    outputs = []
    for lang in langs:
        path = args.output if args.output else args.output_dir / f"TEST_REPORT.{lang}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = build_document(lang, machines, expected, actual, envs, args.results_root)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        outputs.append(path)
        print(f"wrote {path}")
    print(f"  expected cells: {len(expected)} per machine; filled rows: {len(actual)}")


if __name__ == "__main__":
    main()
