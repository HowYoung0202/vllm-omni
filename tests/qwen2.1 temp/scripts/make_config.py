#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generate a run_diffusion_benchmark.py config for one device/parallelism setup.

The generator targets the A3 node; the workload matrix stays identical if the
same flags are reused.

Examples (run from the vllm-omni repo root):
  # single card, both models, both tasks
  python "tests/qwen2.1 temp/scripts/make_config.py" \
      --parallelism tp1 --devices 0 --out "tests/qwen2.1 temp/configs/tp1.json"

  # 4-card Ulysses on devices 4-7
  python .../make_config.py --parallelism sp4 --devices 4,5,6,7 --out .../sp4.json
  # 2-card tensor parallel
  python .../make_config.py --parallelism tp2 --devices 4,5 --out .../tp2.json

  # add the optional step-execution throughput sweep (TP1 only)
  python .../make_config.py --parallelism tp1 --devices 0 --concurrency \
      --out .../tp1_concurrency.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# The perf runner launches the server and the benchmark client with
# cwd=<repo>/tests, so dataset and save-dir paths in configs are resolved
# relative to that directory (not the repo root).
CAMPAIGN_REL = "tests/qwen2.1 temp"
DATA_REL = "examples/Qwen-Image-2.1"


def runner_relative(campaign: str) -> str:
    """Path relative to <repo>/tests, which is the runner subprocess cwd."""
    return campaign[len("tests/") :] if campaign.startswith("tests/") else campaign


def data_relative(data_rel: str) -> str:
    """Dataset path relative to <repo>/tests."""
    return "../" + data_rel if not data_rel.startswith("..") else data_rel


MODEL_PATHS = {
    "base": "/data/models/Qwen-Image-2.1",
    "turbo": "/data/models/Qwen-Image-2.1-Turbo",
}


def parse_devices(raw: str) -> list[str]:
    devices = [d.strip() for d in raw.split(",") if d.strip()]
    if not devices:
        raise SystemExit("--devices must list at least one NPU id, e.g. 0 or 0,1,2,3")
    return devices


def parse_degree(parallelism: str) -> int:
    if parallelism == "tp1":
        return 1
    if parallelism == "tp2":
        return 2
    if parallelism.startswith("sp") and parallelism[2:].isdigit():
        return int(parallelism[2:])
    raise SystemExit(f"--parallelism must be 'tp1', 'tp2' or 'sp<N>', got {parallelism!r}")


def serve_args_for(parallelism: str, degree: int) -> dict:
    common = {"enforce-eager": True, "trust-remote-code": True}
    if parallelism == "tp1":
        return {"num-gpus": 1, **common}
    if parallelism == "tp2":
        # Tensor parallel shards the DiT weights; per the NPU recipe it is
        # latency-neutral at batch 1 and is measured as a reference tier.
        return {"num-gpus": 2, "tensor-parallel-size": 2, **common}
    return {"num-gpus": degree, "ulysses-degree": degree, "ulysses-mode": "strict", **common}


def make_entry(campaign: str, data_rel: str, name, dataset, task, nprompts, steps, width, height, save_dir=None):
    e = {
        "name": name,
        "dataset": "custom",
        "task": task,
        "dataset-path": f"{data_rel}/prompts/{dataset}",
        "num-prompts": nprompts,
        "max-concurrency": 1,
        "warmup-requests": 1,
        "width": width,
        "height": height,
        "num-inference-steps": steps,
        "seed": 42,
        "extra-body": {"true_cfg_scale": 1.0},
    }
    if save_dir:
        e["save-dir"] = save_dir
    return e


def t2i_entries(campaign: str, data_rel: str, model_key: str, steps: int, tag: str, n: int) -> list[dict]:
    entries = [
        make_entry(
            campaign,
            data_rel,
            "anchor_1024_teapot",
            "anchor_teapot.jsonl",
            "t2i",
            5,
            steps,
            1024,
            1024,
            save_dir=f"{campaign}/results/samples/{tag}_anchor",
        ),
    ]
    if model_key == "base":
        entries.append(
            make_entry(
                campaign,
                data_rel,
                "anchor_1024_teapot_steps50",
                "anchor_teapot.jsonl",
                "t2i",
                5,
                50,
                1024,
                1024,
                save_dir=f"{campaign}/results/samples/{tag}_anchor50",
            )
        )
    for label, w, h in (
        ("512_square", 512, 512),
        ("1024_square", 1024, 1024),
        ("1280x704_banner", 1280, 704),
        ("1536_square", 1536, 1536),
    ):
        entries.append(make_entry(campaign, data_rel, f"t2i_{label}", "t2i.jsonl", "t2i", n, steps, w, h))
    return entries


def edit_entries(campaign: str, data_rel: str, steps: int, tag: str, n: int) -> list[dict]:
    entries = []
    for count in (1, 2, 3, 4):
        save = f"{campaign}/results/samples/{tag}_edit4img" if count == 4 else None
        entries.append(
            make_entry(
                campaign,
                data_rel,
                f"edit_{count}img_1024",
                f"edit{count}.jsonl",
                "i2i",
                n,
                steps,
                1024,
                1024,
                save_dir=save,
            )
        )
    return entries


def make_case(test_name, description, model_path, serve_args, endpoint, params, mark=None):
    case = {
        "test_name": test_name,
        "description": description,
        "server_type": "vllm-omni",
        "server_params": {"model": model_path, "serve_args": serve_args},
        "benchmark_endpoint": endpoint,
        "benchmark_params": params,
    }
    if mark:
        # vLLM-Omni requires exactly one hardware_marks object when mark is set.
        case["mark"] = mark
    return case


def build_cases(args) -> list[dict]:
    campaign = runner_relative(args.campaign_rel)
    data_rel = data_relative(args.data_rel)
    degree = parse_degree(args.parallelism)
    devices = parse_devices(args.devices)
    if len(devices) != degree:
        raise SystemExit(f"--parallelism {args.parallelism} needs {degree} device(s), got {len(devices)}: {devices}")
    if args.extreme and args.concurrency:
        raise SystemExit("--extreme and --concurrency are separate runs")
    if args.concurrency and args.parallelism != "tp1":
        raise SystemExit("--concurrency is a TP1 single-card sweep; use --parallelism tp1")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODEL_PATHS:
            raise SystemExit(f"unknown model {m!r}; choose from {sorted(MODEL_PATHS)}")
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in ("t2i", "edit"):
            raise SystemExit(f"unknown task {t!r}; choose from t2i,edit")

    sku = {"a3": "A3"}.get(args.machine.strip().lower())

    def marks(num_cards):
        if not sku:
            return None
        return [
            {"hardware_marks": {"res": {"npu": sku}, "num_cards": num_cards}},
            "full_model",
            "diffusion",
        ]

    serve_args = serve_args_for(args.parallelism, degree)
    path_for = {"base": args.base_model, "turbo": args.turbo_model}
    steps_for = {"base": args.base_steps, "turbo": args.turbo_steps}
    par = args.parallelism
    cases: list[dict] = []

    # --extreme emits ONLY the 2048x2048 t2i probe, so the regular matrix is
    # not re-run just to add the high-resolution cell.
    if args.extreme:
        for model_key in models:
            steps = steps_for[model_key]
            label = "Qwen-Image-2.1-Turbo" if model_key == "turbo" else "Qwen-Image-2.1"
            cases.append(
                make_case(
                    f"test_qwen21_{model_key}_{par}_t2i_2048",
                    f"{label} {par.upper()}: extreme 2048x2048 text-to-image probe",
                    path_for[model_key],
                    serve_args,
                    "/v1/images/generations",
                    [
                        make_entry(
                            campaign,
                            data_rel,
                            "t2i_2048_square",
                            "t2i.jsonl",
                            "t2i",
                            5,
                            steps,
                            2048,
                            2048,
                        )
                    ],
                    mark=marks(degree),
                )
            )
        return cases

    # --concurrency emits ONLY the throughput sweep: the latency matrix lives in
    # the tp1/sp4 configs and must not be duplicated by the sweep phase.
    if not args.concurrency:
        for model_key in models:
            steps = steps_for[model_key]
            tag = f"{model_key}_{par}"
            label = "Qwen-Image-2.1-Turbo" if model_key == "turbo" else "Qwen-Image-2.1"
            step_desc = "8-step fixed distilled schedule" if model_key == "turbo" else f"{steps} steps"
            if "t2i" in tasks:
                cases.append(
                    make_case(
                        f"test_qwen21_{model_key}_{par}_t2i",
                        f"{label} {par.upper()}: t2i anchor + resolution ladder, {step_desc}",
                        path_for[model_key],
                        serve_args,
                        "/v1/images/generations",
                        t2i_entries(campaign, data_rel, model_key, steps, tag, args.num_prompts_t2i),
                        mark=marks(degree),
                    )
                )
            if "edit" in tasks:
                cases.append(
                    make_case(
                        f"test_qwen21_{model_key}_{par}_edit",
                        f"{label} {par.upper()}: multi-image edit ladder 1/2/3/4 condition images "
                        f"(output 1024x1024), {step_desc}",
                        path_for[model_key],
                        serve_args,
                        "/v1/images/edits",
                        edit_entries(campaign, data_rel, steps, tag, args.num_prompts_edit),
                        mark=marks(degree),
                    )
                )

    if args.concurrency:
        conc_args = {
            "num-gpus": 1,
            "step-execution": True,
            "max-num-seqs": 8,
            "enforce-eager": True,
            "trust-remote-code": True,
        }
        for model_key in models:
            label = "Qwen-Image-2.1-Turbo" if model_key == "turbo" else "Qwen-Image-2.1"
            cases.append(
                make_case(
                    f"test_qwen21_{model_key}_tp1_step_exec",
                    f"{label} TP1 step-execution throughput sweep at 1024x1024 (concurrency 1/2/4/8)",
                    path_for[model_key],
                    conc_args,
                    "/v1/images/generations",
                    [
                        {
                            "name": "t2i_1024_conc_sweep",
                            "dataset": "custom",
                            "task": "t2i",
                            "dataset-path": f"{data_rel}/prompts/t2i.jsonl",
                            "num-prompts": [20, 40, 60, 80],
                            "max-concurrency": [1, 2, 4, 8],
                            "warmup-requests": 1,
                            "width": 1024,
                            "height": 1024,
                            "num-inference-steps": steps_for[model_key],
                            "seed": 42,
                            "extra-body": {"true_cfg_scale": 1.0},
                        }
                    ],
                    mark=marks(1),
                )
            )
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallelism", default="tp1")
    ap.add_argument("--devices", default="0")
    ap.add_argument("--models", default="base,turbo")
    ap.add_argument("--tasks", default="t2i,edit")
    ap.add_argument("--base-model", default=MODEL_PATHS["base"])
    ap.add_argument("--turbo-model", default=MODEL_PATHS["turbo"])
    ap.add_argument("--base-steps", type=int, default=20)
    ap.add_argument("--turbo-steps", type=int, default=8)
    ap.add_argument("--num-prompts-t2i", type=int, default=20)
    ap.add_argument("--num-prompts-edit", type=int, default=10)
    ap.add_argument("--concurrency", action="store_true")
    ap.add_argument("--extreme", action="store_true", help="only the 2048x2048 t2i probe")
    ap.add_argument("--campaign-rel", default=CAMPAIGN_REL)
    ap.add_argument("--data-rel", default=DATA_REL)
    ap.add_argument("--machine", default="", help="a3; enables NPU hardware marks")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cases = build_cases(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out}: {len(cases)} case(s)")
    for c in cases:
        print(f"  {c['test_name']}: {len(c['benchmark_params'])} workload(s) on devices {args.devices}")


if __name__ == "__main__":
    main()
