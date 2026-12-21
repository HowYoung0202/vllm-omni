# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generate deterministic run_diffusion_benchmark.py configs from campaign.json."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .campaign import (
    CampaignError,
    config_campaign_rel,
    resolve_model_ref,
    workload_map,
)

RUN_KINDS = ("latency", "memory")


def runner_task(campaign: Mapping[str, Any]) -> str:
    return "t2i" if campaign["task"] == "t2i" else "i2i"


def test_name_for(
    campaign: Mapping[str, Any],
    profile: str,
    *,
    smoke: bool = False,
    run_kind: str = "latency",
    workload_name: str | None = None,
) -> str:
    slug = campaign["slug"].replace("-", "_")
    base = f"test_{slug}_{profile}_{campaign['task']}"
    if smoke:
        return f"{base}_smoke"
    if run_kind == "memory":
        if not workload_name:
            raise CampaignError("memory config test_name requires a workload name")
        return f"{base}_memory_{workload_name}"
    return base


def generation_extra_body(campaign: Mapping[str, Any]) -> dict[str, Any]:
    generation = campaign["generation"]
    extra_body: dict[str, Any] = {"true_cfg_scale": float(generation["true_cfg_scale"])}
    guidance_scale = generation.get("guidance_scale")
    if guidance_scale is not None:
        extra_body["guidance_scale"] = float(guidance_scale)
    negative_prompt = generation.get("negative_prompt")
    if negative_prompt is not None:
        extra_body["negative_prompt"] = negative_prompt
    return extra_body


def select_workloads(
    campaign: Mapping[str, Any],
    *,
    only: list[str] | None = None,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    workloads = [dict(w) for w in campaign["workloads"]]
    if smoke:
        count = int(campaign["smoke"]["workloads_per_task"])
        workloads = workloads[:count]
    if only:
        known = workload_map(campaign)
        unknown = [name for name in only if name not in known]
        if unknown:
            raise CampaignError(f"unknown workload(s) in --only: {unknown}")
        wanted = set(only)
        workloads = [w for w in workloads if w["name"] in wanted]
        if not workloads:
            raise CampaignError("--only selected no workload from the campaign matrix")
    return workloads


def build_workload_param(
    campaign: Mapping[str, Any],
    workload: Mapping[str, Any],
    profile: str,
    machine: str,
    *,
    smoke: bool = False,
    run_kind: str = "latency",
) -> dict[str, Any]:
    generation = campaign["generation"]
    prompt_rel = f"{config_campaign_rel(campaign)}/{campaign['prompts_dir']}/{workload['dataset']}"
    num_prompts = int(workload["num_prompts"])
    warmup_requests = int(workload["warmup_requests"])
    if smoke:
        num_prompts = int(campaign["smoke"]["num_prompts"])
        warmup_requests = int(campaign["smoke"]["warmup_requests"])
    elif run_kind == "memory":
        num_prompts = int(campaign["memory_run"]["num_prompts"])
        warmup_requests = int(campaign["memory_run"]["warmup_requests"])
    param: dict[str, Any] = {
        "name": workload["name"],
        "dataset": "custom",
        "task": runner_task(campaign),
        "dataset-path": prompt_rel,
        "num-prompts": num_prompts,
        "max-concurrency": int(workload["max_concurrency"]),
        "warmup-requests": warmup_requests,
        "warmup-num-inference-steps": int(generation.get("warmup_num_inference_steps", 2)),
        "width": int(workload["width"]),
        "height": int(workload["height"]),
        "num-inference-steps": int(generation["steps"]),
        "seed": int(generation["seed"]),
        "extra-body": generation_extra_body(campaign),
    }
    if run_kind == "latency" and workload["name"] in campaign["sample_workloads"]:
        sample_root = "smoke/samples" if smoke else "samples"
        param["save-dir"] = (
            f"{config_campaign_rel(campaign)}/{campaign['results_dir']}/{machine}/{sample_root}/"
            f"{profile}/{workload['name']}"
        )
    return param


def build_case(
    campaign: Mapping[str, Any],
    profile: str,
    machine: str,
    workloads: list[dict[str, Any]],
    *,
    smoke: bool = False,
    run_kind: str = "latency",
) -> dict[str, Any]:
    if profile not in campaign["profiles"]:
        raise CampaignError(f"unknown profile {profile!r}; available: {list(campaign['profiles'])}")
    if run_kind not in RUN_KINDS:
        raise CampaignError(f"unknown run kind {run_kind!r}; expected one of {RUN_KINDS}")
    if run_kind == "memory" and (smoke or len(workloads) != 1):
        raise CampaignError("memory configs contain exactly one workload and cannot be smoke configs")
    profile_cfg = campaign["profiles"][profile]
    device_count = int(profile_cfg["device_count"])
    serve_args: dict[str, Any] = dict(profile_cfg["serve_args"])
    serve_args["enforce-eager"] = True
    serve_args["trust-remote-code"] = True
    local_path = str(campaign["model"].get("local_path") or "").strip()
    if not local_path:
        serve_args["revision"] = str(campaign["model"]["revision"])
    model_name = str(campaign["model"]["display_name"])
    task_label = str(campaign["task_label"])
    steps = int(campaign["generation"]["steps"])
    description = f"{model_name} {profile.upper()} ({task_label}, {steps} steps): {len(workloads)} workload(s)"
    if smoke:
        description = f"{model_name} TP1 smoke run: {len(workloads)} workload(s), 1 warmup + 1 request"
    elif run_kind == "memory":
        workload = workloads[0]
        description = (
            f"{model_name} {profile.upper()} ({task_label}, {steps} steps): memory run for "
            f"{workload['name']} ({campaign['memory_run']['num_prompts']} requests + "
            f"{campaign['memory_run']['warmup_requests']} warmup)"
        )
    workload_name = workloads[0]["name"] if run_kind == "memory" and workloads else None
    case: dict[str, Any] = {
        "test_name": test_name_for(
            campaign,
            profile,
            smoke=smoke,
            run_kind=run_kind,
            workload_name=workload_name,
        ),
        "description": description,
        "server_type": "vllm-omni",
        "server_params": {
            "model": resolve_model_ref(campaign),
            "serve_args": serve_args,
        },
        "benchmark_endpoint": campaign["endpoint"],
        "benchmark_params": [
            build_workload_param(
                campaign,
                workload,
                profile,
                machine,
                smoke=smoke,
                run_kind=run_kind,
            )
            for workload in workloads
        ],
        "mark": [
            {"hardware_marks": {"res": {"npu": "A3"}, "num_cards": device_count}},
            "full_model",
            "diffusion",
        ],
    }
    return case


def build_config(
    campaign: Mapping[str, Any],
    profile: str,
    machine: str,
    *,
    only: list[str] | None = None,
    smoke: bool = False,
    run_kind: str = "latency",
) -> list[dict[str, Any]]:
    if smoke:
        smoke_profile = str(campaign["smoke"]["profile"])
        if profile != smoke_profile:
            raise CampaignError(f"--smoke only supports profile {smoke_profile!r}, got {profile!r}")
        if run_kind != "latency":
            raise CampaignError("--smoke always uses the latency run kind")
    if run_kind not in RUN_KINDS:
        raise CampaignError(f"unknown run kind {run_kind!r}; expected one of {RUN_KINDS}")
    workloads = select_workloads(campaign, only=only, smoke=smoke)
    if run_kind == "memory":
        if not only or len(only) != 1 or len(workloads) != 1:
            raise CampaignError("--run-kind memory requires exactly one --only workload")
        if workloads[0]["name"] not in campaign["memory_table"]:
            raise CampaignError(f"workload {workloads[0]['name']!r} is not listed in campaign memory_table")
    return [build_case(campaign, profile, machine, workloads, smoke=smoke, run_kind=run_kind)]


def build_memory_config(
    campaign: Mapping[str, Any],
    profile: str,
    machine: str,
    workload_name: str,
) -> list[dict[str, Any]]:
    return build_config(campaign, profile, machine, only=[workload_name], run_kind="memory")


def dumps_config(config: list[dict[str, Any]]) -> str:
    return json.dumps(config, indent=2, ensure_ascii=False) + "\n"


def write_config(config: list[dict[str, Any]], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(dumps_config(config))
    return path
