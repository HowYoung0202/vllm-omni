# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load and validate campaign.json, the single source of truth for the campaign."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

PROFILE_ORDER = ("tp1", "tp2", "sp2", "sp4")
EXPECTED_PROFILE_ARGS: dict[str, dict[str, Any]] = {
    "tp1": {"num-gpus": 1},
    "tp2": {"num-gpus": 2, "tensor-parallel-size": 2},
    "sp2": {"num-gpus": 2, "ulysses-degree": 2, "ulysses-mode": "strict"},
    "sp4": {"num-gpus": 4, "ulysses-degree": 4, "ulysses-mode": "strict"},
}
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


class CampaignError(ValueError):
    """Raised when campaign.json is missing a field or has an invalid value."""


def campaign_dir_from_scripts(scripts_dir: str | Path) -> Path:
    return Path(scripts_dir).resolve().parent


def repo_root_from_campaign_dir(campaign_dir: str | Path) -> Path:
    # <repo>/tests/perf-campaigns/<slug> -> <repo>
    return Path(campaign_dir).resolve().parents[2]


def config_campaign_rel(campaign: Mapping[str, Any]) -> str:
    return f"perf-campaigns/{campaign['slug']}"


def _fail(source: str, message: str) -> None:
    raise CampaignError(f"{source}: {message}")


def _require(obj: Mapping[str, Any], key: str, source: str, ctx: str) -> Any:
    if key not in obj:
        _fail(source, f"missing field '{ctx}.{key}'" if ctx else f"missing field '{key}'")
    return obj[key]


def _require_str(value: Any, source: str, field: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        _fail(source, f"field '{field}' must be a non-empty string")
    return value


def _require_int(value: Any, source: str, field: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _fail(source, f"field '{field}' must be an integer >= {minimum}")
    return value


def _require_number(
    value: Any,
    source: str,
    field: str,
    *,
    positive: bool = False,
    allow_none: bool = False,
) -> float | int | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        _fail(source, f"field '{field}' must be a finite number")
    number = float(value)
    if positive and number <= 0:
        _fail(source, f"field '{field}' must be positive")
    return value


def _validate_profiles(data: Mapping[str, Any], source: str) -> None:
    profiles = _require(data, "profiles", source, "")
    if not isinstance(profiles, dict) or not profiles:
        _fail(source, "field 'profiles' must be a non-empty object")
    unknown = sorted(set(profiles) - set(PROFILE_ORDER))
    if unknown:
        _fail(source, f"unknown profile(s): {unknown}; allowed: {list(PROFILE_ORDER)}")
    for name, profile in profiles.items():
        if not isinstance(profile, dict):
            _fail(source, f"profiles.{name} must be an object")
        device_count = _require_int(
            _require(profile, "device_count", source, f"profiles.{name}"), source, f"profiles.{name}.device_count"
        )
        devices = _require(profile, "devices", source, f"profiles.{name}")
        if not isinstance(devices, list) or len(devices) != device_count:
            _fail(source, f"profiles.{name}.devices must list exactly {device_count} device id(s)")
        for device in devices:
            if not isinstance(device, str) or not device.isdigit():
                _fail(source, f"profiles.{name}.devices entries must be digit strings")
            if int(device) >= 16:
                _fail(source, f"profiles.{name}.devices entry {device!r} is outside A3 die range 0-15")
        serve_args = _require(profile, "serve_args", source, f"profiles.{name}")
        if not isinstance(serve_args, dict):
            _fail(source, f"profiles.{name}.serve_args must be an object")
        expected = EXPECTED_PROFILE_ARGS[name]
        for key, expected_value in expected.items():
            if serve_args.get(key) != expected_value:
                _fail(source, f"profiles.{name}.serve_args['{key}'] must be {expected_value!r}")
        extra = sorted(set(serve_args) - set(expected) - {"vae-use-tiling"})
        if extra:
            _fail(source, f"profiles.{name}.serve_args has unexpected key(s): {extra}")
        if "vae-use-tiling" in serve_args and not isinstance(serve_args["vae-use-tiling"], bool):
            _fail(source, f"profiles.{name}.serve_args['vae-use-tiling'] must be a bool")


def _validate_workloads(data: Mapping[str, Any], source: str) -> None:
    task = data.get("task")
    workloads = _require(data, "workloads", source, "")
    if not isinstance(workloads, list) or not workloads:
        _fail(source, "field 'workloads' must be a non-empty list")
    seen: set[str] = set()
    for index, workload in enumerate(workloads):
        ctx = f"workloads[{index}]"
        if not isinstance(workload, dict):
            _fail(source, f"{ctx} must be an object")
        name = _require_str(_require(workload, "name", source, ctx), source, f"{ctx}.name")
        if not _NAME_RE.match(name):
            _fail(source, f"{ctx}.name {name!r} contains unsupported characters")
        if name in seen:
            _fail(source, f"duplicate workload name {name!r}")
        seen.add(name)
        dataset = _require_str(_require(workload, "dataset", source, ctx), source, f"{ctx}.dataset")
        if "/" in dataset or "\\" in dataset or ".." in dataset:
            _fail(source, f"{ctx}.dataset must be a plain file name")
        _require_int(_require(workload, "width", source, ctx), source, f"{ctx}.width")
        _require_int(_require(workload, "height", source, ctx), source, f"{ctx}.height")
        condition_images = _require_int(
            _require(workload, "condition_images", source, ctx), source, f"{ctx}.condition_images", minimum=0
        )
        if task == "t2i" and condition_images != 0:
            _fail(source, f"{ctx}.condition_images must be 0 for task 't2i'")
        if task == "edit" and condition_images < 1:
            _fail(source, f"{ctx}.condition_images must be >= 1 for task 'edit'")
        _require_int(_require(workload, "num_prompts", source, ctx), source, f"{ctx}.num_prompts")
        _require_int(_require(workload, "warmup_requests", source, ctx), source, f"{ctx}.warmup_requests", minimum=0)
        _require_int(_require(workload, "max_concurrency", source, ctx), source, f"{ctx}.max_concurrency")
        if "label" in workload:
            _require_str(workload["label"], source, f"{ctx}.label")


def _validate_names_list(data: Mapping[str, Any], key: str, source: str, *, allow_empty: bool) -> None:
    names = _require(data, key, source, "")
    if not isinstance(names, list) or (not allow_empty and not names):
        _fail(source, f"field '{key}' must be a {'non-empty ' if not allow_empty else ''}list")
    known = {w.get("name") for w in data.get("workloads", []) if isinstance(w, dict)}
    if len(names) != len(set(names)):
        _fail(source, f"field '{key}' contains duplicate workload names")
    unknown = [name for name in names if name not in known]
    if unknown:
        _fail(source, f"field '{key}' references unknown workload(s): {unknown}")


def validate_campaign(data: Any, source: str = "campaign.json") -> dict[str, Any]:
    """Validate the campaign schema and return the data unchanged."""
    if not isinstance(data, dict):
        _fail(source, "top-level value must be a JSON object")
    schema_version = _require(data, "schema_version", source, "")
    if schema_version != 1:
        _fail(source, "field 'schema_version' must be 1")
    slug = _require_str(_require(data, "slug", source, ""), source, "slug")
    if not _SLUG_RE.match(slug):
        _fail(source, f"field 'slug' {slug!r} must be lowercase letters, digits and hyphens")
    model = _require(data, "model", source, "")
    if not isinstance(model, dict):
        _fail(source, "field 'model' must be an object")
    _require_str(_require(model, "display_name", source, "model"), source, "model.display_name")
    _require_str(_require(model, "hf_id", source, "model"), source, "model.hf_id")
    revision = _require_str(_require(model, "revision", source, "model"), source, "model.revision")
    if not _REVISION_RE.match(revision):
        _fail(source, "model.revision must be a pinned 40-character lowercase hex commit")
    local_path = model.get("local_path", "")
    if not isinstance(local_path, str):
        _fail(source, "model.local_path must be a string")
    if local_path.strip() and not (Path(local_path).is_absolute() or PurePosixPath(local_path).is_absolute()):
        _fail(source, "model.local_path must be an absolute path when set")

    task = _require(data, "task", source, "")
    if task not in {"t2i", "edit"}:
        _fail(source, "field 'task' must be 't2i' or 'edit'")
    _require_str(_require(data, "task_label", source, ""), source, "task_label")
    endpoint = _require_str(_require(data, "endpoint", source, ""), source, "endpoint")
    expected_endpoint = "/v1/images/generations" if task == "t2i" else "/v1/images/edits"
    if endpoint != expected_endpoint:
        _fail(source, f"endpoint for task '{task}' must be {expected_endpoint!r}, got {endpoint!r}")

    generation = _require(data, "generation", source, "")
    if not isinstance(generation, dict):
        _fail(source, "field 'generation' must be an object")
    _require_int(_require(generation, "steps", source, "generation"), source, "generation.steps")
    seed = _require(generation, "seed", source, "generation")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        _fail(source, "generation.seed must be a non-negative integer")
    _require_number(
        _require(generation, "true_cfg_scale", source, "generation"),
        source,
        "generation.true_cfg_scale",
        positive=True,
    )
    guidance_scale = generation.get("guidance_scale")
    if task == "edit":
        if guidance_scale is None:
            _fail(source, "generation.guidance_scale is required for task 'edit'")
        _require_number(guidance_scale, source, "generation.guidance_scale", positive=True)
    elif guidance_scale is not None:
        _fail(source, "generation.guidance_scale must be null for task 't2i'")
    negative_prompt = generation.get("negative_prompt")
    if negative_prompt is not None and not isinstance(negative_prompt, str):
        _fail(source, "generation.negative_prompt must be a string or null")
    if "warmup_num_inference_steps" in generation:
        _require_int(
            generation["warmup_num_inference_steps"],
            source,
            "generation.warmup_num_inference_steps",
            minimum=1,
        )

    max_samples = data.get("max_samples_per_cell")
    if max_samples is not None:
        _require_int(max_samples, source, "max_samples_per_cell", minimum=1)

    _validate_profiles(data, source)
    _validate_workloads(data, source)
    _validate_names_list(data, "sample_workloads", source, allow_empty=True)
    _validate_names_list(data, "memory_table", source, allow_empty=False)

    smoke = _require(data, "smoke", source, "")
    if not isinstance(smoke, dict):
        _fail(source, "field 'smoke' must be an object")
    profile = _require_str(_require(smoke, "profile", source, "smoke"), source, "smoke.profile")
    if profile != "tp1":
        _fail(source, "smoke.profile must be 'tp1'")
    if profile not in data.get("profiles", {}):
        _fail(source, "smoke.profile 'tp1' is not present in profiles")
    _require_int(_require(smoke, "workloads_per_task", source, "smoke"), source, "smoke.workloads_per_task")
    _require_int(_require(smoke, "num_prompts", source, "smoke"), source, "smoke.num_prompts")
    _require_int(_require(smoke, "warmup_requests", source, "smoke"), source, "smoke.warmup_requests", minimum=0)

    memory_run = _require(data, "memory_run", source, "")
    if not isinstance(memory_run, dict):
        _fail(source, "field 'memory_run' must be an object")
    _require_int(_require(memory_run, "num_prompts", source, "memory_run"), source, "memory_run.num_prompts")
    _require_int(
        _require(memory_run, "warmup_requests", source, "memory_run"),
        source,
        "memory_run.warmup_requests",
        minimum=0,
    )

    timeouts = _require(data, "timeouts", source, "")
    if not isinstance(timeouts, dict):
        _fail(source, "field 'timeouts' must be an object")
    for timeout_key in ("server_start_s", "request_s", "run_s"):
        _require_int(
            _require(timeouts, timeout_key, source, "timeouts"),
            source,
            f"timeouts.{timeout_key}",
            minimum=1,
        )
    overrides = timeouts.get("request_s_overrides", {})
    if not isinstance(overrides, dict):
        _fail(source, "timeouts.request_s_overrides must be an object")
    known_workloads = {str(w.get("name")) for w in data.get("workloads", []) if isinstance(w, dict)}
    for name, value in overrides.items():
        if name not in known_workloads:
            _fail(source, f"timeouts.request_s_overrides references unknown workload {name!r}")
        _require_int(value, source, f"timeouts.request_s_overrides.{name}", minimum=1)

    recipe = _require_str(_require(data, "recipe", source, ""), source, "recipe")
    if recipe.startswith("/") or ".." in Path(recipe).parts:
        _fail(source, "recipe must be a relative repo path")
    image = _require(data, "image", source, "")
    if not isinstance(image, dict):
        _fail(source, "field 'image' must be an object")
    _require_str(_require(image, "tag", source, "image"), source, "image.tag")
    _require_str(_require(image, "container_default", source, "image"), source, "image.container_default")
    for field in ("inputs_dir", "prompts_dir", "assets_dir", "results_dir"):
        value = _require_str(_require(data, field, source, ""), source, field)
        if Path(value).is_absolute() or ".." in Path(value).parts:
            _fail(source, f"field '{field}' must be a relative path inside the campaign")
    return data


def load_campaign(campaign_path: str | Path) -> dict[str, Any]:
    path = Path(campaign_path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CampaignError(f"cannot read campaign file {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CampaignError(f"{path}: invalid JSON: {exc}") from exc
    return validate_campaign(data, str(path))


def workload_map(campaign: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(w["name"]): dict(w) for w in campaign["workloads"]}


def resolve_model_ref(campaign: Mapping[str, Any]) -> str:
    local_path = str(campaign["model"].get("local_path") or "").strip()
    return local_path if local_path else str(campaign["model"]["hf_id"])


def resolve_profile_devices(
    campaign: Mapping[str, Any], profile: str, environ: Mapping[str, str] | None = None
) -> list[str]:
    env = os.environ if environ is None else environ
    if profile not in campaign["profiles"]:
        raise CampaignError(f"unknown profile {profile!r}; available: {list(campaign['profiles'])}")
    profile_cfg = campaign["profiles"][profile]
    device_count = int(profile_cfg["device_count"])
    specific = env.get(f"DEVICES_{profile.upper()}")
    raw = specific if specific is not None and specific.strip() else env.get("DEVICES", "")
    if not raw.strip():
        return list(profile_cfg["devices"])
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    for token in tokens:
        if not token.isdigit():
            raise CampaignError(f"DEVICES must list numeric NPU ids, got {token!r}")
    if len(tokens) < device_count:
        raise CampaignError(f"profile {profile!r} needs {device_count} device id(s), got {len(tokens)}: {tokens}")
    if specific is not None and specific.strip() and len(tokens) != device_count:
        raise CampaignError(
            f"DEVICES_{profile.upper()} must list exactly {device_count} device id(s), got {len(tokens)}"
        )
    return tokens[:device_count]


def resolve_server_start_timeout(campaign: Mapping[str, Any]) -> float:
    return float(campaign["timeouts"]["server_start_s"])


def resolve_run_timeout(campaign: Mapping[str, Any]) -> float:
    return float(campaign["timeouts"]["run_s"])


def resolve_request_timeout(campaign: Mapping[str, Any], workload_names: list[str] | None = None) -> float:
    timeouts = campaign["timeouts"]
    base = float(timeouts["request_s"])
    overrides = timeouts.get("request_s_overrides") or {}
    if not workload_names:
        return base
    resolved = [float(overrides.get(name, base)) for name in workload_names]
    return max(resolved) if resolved else base


def campaign_digest(
    campaign: Mapping[str, Any],
    *,
    profile: str,
    workload: str | Mapping[str, Any],
    run_kind: str,
) -> str:
    """Hash the campaign fields that affect one summary's measurement result.

    Latency and memory digests are scoped independently: changing memory_run
    does not invalidate latency summaries, and changing latency sample counts
    does not invalidate memory summaries.
    """
    if isinstance(workload, Mapping):
        workload_data = dict(workload)
    else:
        workload_data = dict(workload_map(campaign).get(str(workload), {"name": str(workload)}))
    model = campaign["model"]
    model_payload: dict[str, Any] = {
        "hf_id": model["hf_id"],
        "revision": model["revision"],
    }
    local_path = str(model.get("local_path") or "").strip()
    if local_path:
        model_payload["local_path"] = local_path
    profiles = campaign.get("profiles", {})
    profile_cfg = profiles.get(profile, {}) if isinstance(profiles, Mapping) else {}
    serve_args = profile_cfg.get("serve_args", {}) if isinstance(profile_cfg, Mapping) else {}
    device_count = profile_cfg.get("device_count") if isinstance(profile_cfg, Mapping) else None
    payload: dict[str, Any] = {
        "run_kind": run_kind,
        "model": model_payload,
        "task": campaign["task"],
        "endpoint": campaign["endpoint"],
        "image": {"tag": campaign["image"]["tag"]},
        "generation": dict(campaign["generation"]),
        "profile": {
            "name": profile,
            "serve_args": dict(serve_args),
            "device_count": int(device_count) if isinstance(device_count, int) else device_count,
        },
    }
    if run_kind == "memory":
        memory_workload_fields = ("name", "dataset", "width", "height", "condition_images", "max_concurrency")
        memory_run = campaign["memory_run"]
        payload["workload"] = {field: workload_data.get(field) for field in memory_workload_fields}
        payload["memory_run"] = {
            "num_prompts": int(memory_run["num_prompts"]),
            "warmup_requests": int(memory_run["warmup_requests"]),
        }
    else:
        latency_workload_fields = (
            "dataset",
            "width",
            "height",
            "condition_images",
            "num_prompts",
            "warmup_requests",
            "max_concurrency",
        )
        payload["workload"] = {field: workload_data.get(field) for field in latency_workload_fields}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_counts(campaign: Mapping[str, Any]) -> dict[str, Any]:
    workloads = campaign["workloads"]
    profiles = list(campaign["profiles"].keys())
    measured_per_profile = sum(int(w["num_prompts"]) for w in workloads)
    warmup_per_profile = sum(int(w["warmup_requests"]) for w in workloads)
    memory_names = list(campaign["memory_table"])
    memory_run = campaign["memory_run"]
    memory_runs = len(profiles) * len(memory_names)
    return {
        "workloads": len(workloads),
        "profiles": len(profiles),
        "runs": len(workloads) * len(profiles),
        "measured_requests_per_profile": measured_per_profile,
        "warmup_requests_per_profile": warmup_per_profile,
        "total_measured_requests": measured_per_profile * len(profiles),
        "total_requests_including_warmup": (measured_per_profile + warmup_per_profile) * len(profiles),
        "smoke_runs": int(campaign["smoke"]["workloads_per_task"]),
        "sample_workloads": list(campaign["sample_workloads"]),
        "memory_table": memory_names,
        "latency_service_starts": len(profiles),
        "memory_runs": memory_runs,
        "memory_service_starts": memory_runs,
        "total_service_starts": len(profiles) + memory_runs,
        "total_workload_runs": len(workloads) * len(profiles) + memory_runs,
        "memory_measured_requests_per_run": int(memory_run["num_prompts"]),
        "memory_warmup_requests_per_run": int(memory_run["warmup_requests"]),
        "memory_total_requests": memory_runs * (int(memory_run["num_prompts"]) + int(memory_run["warmup_requests"])),
    }
