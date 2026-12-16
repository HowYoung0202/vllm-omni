# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Turn runner raw records + npu-smi samples into per-workload summary JSON files."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .campaign import (
    CampaignError,
    campaign_digest,
    load_campaign,
    resolve_profile_devices,
    workload_map,
)

_NPU_ROW_RE = re.compile(r"^\|\s*\d+\s+(\d+)\s*\|[^|]*\|\s*([^|]+)\|")
_NPU_HBM_PAIR_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
MB_PER_GB = 1024.0


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return int(value)


def parse_npu_hbm_used_mb(text: str) -> dict[str, list[int]]:
    """Parse npu-smi info text into {device_id: [hbm_used_mb, ...]}."""
    samples: dict[str, list[int]] = {}
    for line in text.splitlines():
        match = _NPU_ROW_RE.match(line.strip())
        if match is None:
            continue
        device = match.group(1)
        pairs = _NPU_HBM_PAIR_RE.findall(match.group(2))
        if len(pairs) < 2:
            continue
        used_mb = int(pairs[-1][0])
        samples.setdefault(device, []).append(used_mb)
    return samples


def summarize_memory(sample_texts: Sequence[str], devices: Sequence[str]) -> dict[str, Any] | None:
    """Return per-die peak/mean HBM in GB (1 GB = 1024 MB) and their means."""
    combined = "\n".join(sample_texts)
    parsed = parse_npu_hbm_used_mb(combined)
    per_die: dict[str, dict[str, Any]] = {}
    peaks_gb: list[float] = []
    means_gb: list[float] = []
    for device in devices:
        values = parsed.get(str(device), [])
        if not values:
            continue
        peak_mb = max(values)
        mean_mb = sum(values) / len(values)
        peak_gb = round(peak_mb / MB_PER_GB, 3)
        mean_gb = round(mean_mb / MB_PER_GB, 3)
        per_die[str(device)] = {
            "peak_gb": peak_gb,
            "mean_gb": mean_gb,
            "peak_mb": peak_mb,
            "mean_mb": round(mean_mb, 3),
            "samples": len(values),
        }
        peaks_gb.append(peak_gb)
        means_gb.append(mean_gb)
    if not per_die:
        return None
    complete = len(per_die) == len(devices)
    return {
        "unit": "GB",
        "mb_per_gb": MB_PER_GB,
        "devices": [str(d) for d in devices],
        "per_die": per_die,
        "peak_hbm_per_die_gb": round(sum(peaks_gb) / len(peaks_gb), 3) if complete else None,
        "mean_hbm_per_die_gb": round(sum(means_gb) / len(means_gb), 3) if complete else None,
        "complete": complete,
    }


def classify_failure(errors: Sequence[str] | str | None, fallback_log: str = "") -> str:
    parts: list[str] = []
    if isinstance(errors, str):
        parts.append(errors)
    elif errors:
        parts.extend(str(item) for item in errors)
    error_text = "\n".join(parts)
    combined = (error_text + "\n" + fallback_log).lower()
    if "out of memory" in combined or re.search(r"\boom\b", combined):
        return "OOM"
    if "timeout" in combined or "timed out" in combined or "timeouterror" in combined:
        return "timeout"
    if error_text.strip():
        first = error_text.strip().splitlines()[0].strip()
        return first[:200]
    for line in fallback_log.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if lowered.startswith(("error", "runtimeerror", "assertionerror", "valueerror", "httperror")):
            return stripped[:200]
    return "no successful result"


def summary_is_success(summary: Mapping[str, Any] | None) -> bool:
    if not isinstance(summary, Mapping):
        return False
    if summary.get("status") != "success":
        return False
    if _as_int(summary.get("failed"), 0) != 0:
        return False
    if _as_int(summary.get("completed"), 0) <= 0:
        return False
    return isinstance(summary.get("median_s"), (int, float))


def summary_matches_campaign(
    summary: Mapping[str, Any] | None,
    campaign: Mapping[str, Any],
    *,
    profile: str,
    workload: str,
    run_kind: str,
) -> bool:
    if not isinstance(summary, Mapping):
        return False
    recorded = summary.get("campaign_digest")
    if not isinstance(recorded, str) or not recorded:
        return False
    expected = campaign_digest(campaign, profile=profile, workload=workload, run_kind=run_kind)
    return recorded == expected


def summary_is_current(
    summary: Mapping[str, Any] | None,
    campaign: Mapping[str, Any],
    *,
    profile: str,
    workload: str,
    run_kind: str,
) -> bool:
    return summary_is_success(summary) and summary_matches_campaign(
        summary, campaign, profile=profile, workload=workload, run_kind=run_kind
    )


def summary_file_is_success(
    path: str | Path,
    campaign: Mapping[str, Any] | None = None,
    *,
    profile: str | None = None,
    workload: str | None = None,
    run_kind: str = "latency",
) -> bool:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if campaign is None:
        return summary_is_success(data)
    if not isinstance(data, Mapping):
        return False
    summary_profile = profile or data.get("profile")
    summary_workload = workload if workload is not None else data.get("workload")
    if not isinstance(summary_profile, str) or not isinstance(summary_workload, str) or not summary_workload:
        return False
    return summary_is_current(data, campaign, profile=summary_profile, workload=summary_workload, run_kind=run_kind)


def load_raw_records(raw_dir: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    raw_path = Path(raw_dir)
    if not raw_path.is_dir():
        return records
    for path in sorted(raw_path.glob("diffusion_result_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    item = dict(item)
                    item.setdefault("_raw_file", str(path))
                    records.append(item)
    return records


def select_latest_record(records: Sequence[Mapping[str, Any]], workload_name: str) -> dict[str, Any] | None:
    matches: list[tuple[str, int, Mapping[str, Any]]] = []
    for index, record in enumerate(records):
        params = record.get("benchmark_params")
        if not isinstance(params, Mapping) or str(params.get("name", "")) != workload_name:
            continue
        matches.append((str(record.get("timestamp") or ""), index, record))
    if not matches:
        return None
    return dict(max(matches, key=lambda item: (item[0], item[1]))[2])


def _artifacts(
    *,
    raw_file: str | None = None,
    log_file: str | None = None,
    omni_timing_file: str | None = None,
    npu_before: str | None = None,
    npu_samples: str | None = None,
    npu_after: str | None = None,
    config_file: str | None = None,
) -> dict[str, Any]:
    return {
        "raw_file": raw_file,
        "log_file": log_file,
        "omni_timing_file": omni_timing_file,
        "npu_before": npu_before,
        "npu_samples": npu_samples,
        "npu_after": npu_after,
        "config_file": config_file,
    }


def _memory_failure_reason(memory: Mapping[str, Any] | None) -> str | None:
    if memory is None:
        return "memory samples missing"
    if not memory.get("complete"):
        return "memory samples incomplete"
    if not isinstance(memory.get("peak_hbm_per_die_gb"), (int, float)) or isinstance(
        memory.get("peak_hbm_per_die_gb"), bool
    ):
        return "memory peak missing"
    return None


def record_to_summary(
    campaign: Mapping[str, Any],
    *,
    machine: str,
    profile: str,
    git_sha: str,
    record: Mapping[str, Any],
    memory: Mapping[str, Any] | None,
    artifacts: Mapping[str, Any],
    fallback_log: str = "",
    run_kind: str = "latency",
    run_id: str = "",
) -> dict[str, Any]:
    params = record.get("benchmark_params")
    params = params if isinstance(params, Mapping) else {}
    name = str(params.get("name", ""))
    wmap = workload_map(campaign)
    workload = wmap.get(name, {})
    result = record.get("result")
    result = result if isinstance(result, Mapping) else {}
    expected = _as_int(params.get("num-prompts", workload.get("num_prompts")), 0)
    completed = _as_int(result.get("completed_requests", record.get("completed")), 0)
    failed = _as_int(result.get("failed_requests", record.get("failed")), 0)
    success = completed == expected and failed == 0 and completed > 0
    errors = result.get("request_errors")
    error_texts = (
        [str(item) for item in errors] if isinstance(errors, Sequence) and not isinstance(errors, (str, bytes)) else []
    )
    error: str | None = None
    if not success:
        if error_texts:
            error = classify_failure(error_texts, fallback_log)
        elif failed > 0:
            error = classify_failure([], fallback_log)
            if error == "no successful result":
                error = f"{failed} failed request(s)"
        else:
            error = f"incomplete: {completed}/{expected} requests completed"
            log_reason = classify_failure([], fallback_log)
            if log_reason != "no successful result":
                error = f"{error} ({log_reason})"
    if run_kind == "memory":
        memory_reason = _memory_failure_reason(memory)
        if memory_reason is not None:
            success = False
            if not error:
                error = memory_reason
    generation = campaign["generation"]
    timestamp = str(record.get("timestamp") or "")
    return {
        "schema_version": 1,
        "slug": campaign["slug"],
        "machine": machine,
        "profile": profile,
        "workload": name,
        "run_kind": run_kind,
        "run_id": run_id,
        "task": campaign["task"],
        "model_id": campaign["model"]["hf_id"],
        "model_revision": campaign["model"]["revision"],
        "campaign_digest": campaign_digest(campaign, profile=profile, workload=name, run_kind=run_kind),
        "git_sha": git_sha,
        "timestamp": timestamp,
        "steps": _as_int(params.get("num-inference-steps"), int(generation["steps"])),
        "true_cfg_scale": float(generation["true_cfg_scale"]),
        "guidance_scale": generation.get("guidance_scale"),
        "negative_prompt": generation.get("negative_prompt"),
        "width": _as_int(params.get("width"), int(workload.get("width", 0))),
        "height": _as_int(params.get("height"), int(workload.get("height", 0))),
        "condition_images": _as_int(workload.get("condition_images"), 0),
        "num_prompts": expected,
        "warmup_requests": _as_int(params.get("warmup-requests"), _as_int(workload.get("warmup_requests"), 0)),
        "max_concurrency": _as_int(params.get("max-concurrency"), _as_int(workload.get("max_concurrency"), 1)),
        "status": "success" if success else "failed",
        "error": error,
        "median_s": _as_float(result.get("latency_median", record.get("latency_median"))),
        "mean_s": _as_float(result.get("latency_mean", record.get("latency_mean"))),
        "p95_s": _as_float(result.get("latency_p95", record.get("latency_p95"))),
        "p99_s": _as_float(result.get("latency_p99", record.get("latency_p99"))),
        "throughput_qps": _as_float(result.get("throughput_qps", record.get("throughput_qps"))),
        "completed": completed,
        "failed": failed,
        "request_errors": error_texts[:10],
        "memory": dict(memory) if memory is not None else None,
        "artifacts": dict(artifacts),
    }


def build_failed_summary(
    campaign: Mapping[str, Any],
    *,
    machine: str,
    profile: str,
    git_sha: str,
    workload: Mapping[str, Any],
    reason: str,
    artifacts: Mapping[str, Any],
    timestamp: str,
    memory: Mapping[str, Any] | None = None,
    run_kind: str = "latency",
    run_id: str = "",
) -> dict[str, Any]:
    generation = campaign["generation"]
    return {
        "schema_version": 1,
        "slug": campaign["slug"],
        "machine": machine,
        "profile": profile,
        "workload": workload["name"],
        "run_kind": run_kind,
        "run_id": run_id,
        "task": campaign["task"],
        "model_id": campaign["model"]["hf_id"],
        "model_revision": campaign["model"]["revision"],
        "campaign_digest": campaign_digest(campaign, profile=profile, workload=workload, run_kind=run_kind),
        "git_sha": git_sha,
        "timestamp": timestamp,
        "steps": int(generation["steps"]),
        "true_cfg_scale": float(generation["true_cfg_scale"]),
        "guidance_scale": generation.get("guidance_scale"),
        "negative_prompt": generation.get("negative_prompt"),
        "width": int(workload["width"]),
        "height": int(workload["height"]),
        "condition_images": int(workload["condition_images"]),
        "num_prompts": int(workload["num_prompts"]),
        "warmup_requests": int(workload["warmup_requests"]),
        "max_concurrency": int(workload["max_concurrency"]),
        "status": "failed",
        "error": reason,
        "median_s": None,
        "mean_s": None,
        "p95_s": None,
        "p99_s": None,
        "throughput_qps": None,
        "completed": 0,
        "failed": 0,
        "request_errors": [],
        "memory": dict(memory) if memory is not None else None,
        "artifacts": dict(artifacts),
    }


def _failure_in_campaign(campaign: Mapping[str, Any], summary: Mapping[str, Any]) -> bool:
    run_kind = str(summary.get("run_kind") or "latency")
    profile = summary.get("profile")
    workload = summary.get("workload")
    if not isinstance(profile, str) or not isinstance(workload, str) or not workload:
        return False
    profiles = campaign.get("profiles", {})
    if not isinstance(profiles, Mapping) or profile not in profiles:
        return False
    workloads = [str(item["name"]) for item in campaign.get("workloads", []) if isinstance(item, Mapping)]
    if run_kind == "latency":
        allowed = set(workloads)
    elif run_kind == "memory":
        allowed = {str(name) for name in campaign.get("memory_table", [])}
    elif run_kind == "smoke":
        smoke = campaign.get("smoke", {})
        if not isinstance(smoke, Mapping) or profile != smoke.get("profile"):
            return False
        count = int(smoke.get("workloads_per_task", 1))
        allowed = set(workloads[:count])
    else:
        return False
    if workload not in allowed:
        return False
    return summary_matches_campaign(summary, campaign, profile=profile, workload=workload, run_kind=run_kind)


def refresh_failures(
    summaries_dir: str | Path,
    failures_file: str | Path,
    *,
    campaign: Mapping[str, Any] | None = None,
    machine: str,
    updated_at: str | None = None,
) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    root = Path(summaries_dir)
    if root.is_dir():
        for path in sorted(root.rglob("*.json")):
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(summary, dict) or summary_is_success(summary):
                continue
            if campaign is not None and not _failure_in_campaign(campaign, summary):
                continue
            failures.append(
                {
                    "run_kind": summary.get("run_kind") or "latency",
                    "profile": summary.get("profile"),
                    "workload": summary.get("workload"),
                    "reason": summary.get("error") or "failed",
                    "timestamp": summary.get("timestamp"),
                    "summary_file": str(path),
                }
            )
    failures.sort(
        key=lambda item: (
            str(item.get("run_kind") or ""),
            str(item.get("profile") or ""),
            str(item.get("workload") or ""),
        )
    )
    payload = {
        "schema_version": 1,
        "machine": machine,
        "updated_at": updated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "failures": failures,
    }
    out = Path(failures_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return failures


def _read_text_or_empty(path: str | None) -> str:
    if not path:
        return ""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def summarize_run(
    *,
    campaign: Mapping[str, Any],
    machine: str,
    profile: str,
    raw_dir: str | Path,
    config_path: str | Path,
    summaries_dir: str | Path,
    devices: Sequence[str],
    git_sha: str,
    run_timestamp: str,
    exit_code: int = 0,
    npu_samples: str | None = None,
    npu_before: str | None = None,
    npu_after: str | None = None,
    log_file: str | None = None,
    timing_file: str | None = None,
    failures_file: str | Path | None = None,
    run_kind: str = "latency",
    run_id: str = "",
) -> list[dict[str, Any]]:
    config_data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    selected_params: list[dict[str, Any]] = []
    case_names: set[str] = set()
    for case in config_data:
        if isinstance(case, dict) and case.get("test_name"):
            case_names.add(str(case["test_name"]))
        for param in case.get("benchmark_params", []):
            if isinstance(param, dict):
                selected_params.append(param)
    wmap = workload_map(campaign)
    raw_records = load_raw_records(raw_dir)
    if case_names:
        raw_records = [record for record in raw_records if str(record.get("test_name", "")) in case_names]
    log_text = _read_text_or_empty(log_file)
    sample_text = _read_text_or_empty(npu_samples)
    # Memory peaks must come from during-run samples only; never fall back to
    # the single before/after snapshots.
    memory = (
        summarize_memory([sample_text], devices)
        if run_kind == "memory" and parse_npu_hbm_used_mb(sample_text)
        else None
    )
    summaries: list[dict[str, Any]] = []
    for param in selected_params:
        name = str(param["name"])
        record = select_latest_record(raw_records, name)
        artifacts = _artifacts(
            raw_file=str(record.get("_raw_file")) if record is not None else None,
            log_file=log_file,
            omni_timing_file=timing_file,
            npu_before=npu_before,
            npu_samples=npu_samples,
            npu_after=npu_after,
            config_file=str(config_path),
        )
        if record is not None:
            summary = record_to_summary(
                campaign,
                machine=machine,
                profile=profile,
                git_sha=git_sha,
                record=record,
                memory=memory,
                artifacts=artifacts,
                fallback_log=log_text,
                run_kind=run_kind,
                run_id=run_id,
            )
            if summary["status"] != "success" and not summary.get("error"):
                summary["error"] = classify_failure([], log_text)
        else:
            workload = wmap.get(
                name,
                {
                    "name": name,
                    "width": 0,
                    "height": 0,
                    "condition_images": 0,
                    "num_prompts": 1,
                    "warmup_requests": 0,
                    "max_concurrency": 1,
                },
            )
            reason = classify_failure([], log_text)
            if reason == "no successful result":
                reason = f"runner exit code {exit_code}: no result record" if exit_code else "no result record"
            summary = build_failed_summary(
                campaign,
                machine=machine,
                profile=profile,
                git_sha=git_sha,
                workload=workload,
                reason=reason,
                artifacts=artifacts,
                timestamp=run_timestamp,
                memory=memory,
                run_kind=run_kind,
                run_id=run_id,
            )
        target = Path(summaries_dir) / run_kind / profile / f"{name}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summaries.append(summary)
    if failures_file is not None:
        refresh_failures(summaries_dir, failures_file, campaign=campaign, machine=machine)
    return summaries


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--is-success", metavar="SUMMARY_JSON")
    parser.add_argument("--refresh-failures-only", action="store_true")
    parser.add_argument("--campaign")
    parser.add_argument("--machine", default="a3")
    parser.add_argument("--profile")
    parser.add_argument("--workload")
    parser.add_argument("--raw-dir")
    parser.add_argument("--config")
    parser.add_argument("--summaries-dir")
    parser.add_argument("--devices", default="")
    parser.add_argument("--npu-samples")
    parser.add_argument("--npu-before")
    parser.add_argument("--npu-after")
    parser.add_argument("--log-file")
    parser.add_argument("--timing-file")
    parser.add_argument("--git-sha", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--run-timestamp", default="")
    parser.add_argument("--exit-code", type=int, default=0)
    parser.add_argument("--failures-file")
    parser.add_argument("--run-kind", choices=["latency", "memory", "smoke"], default="latency")
    args = parser.parse_args(argv)

    if args.is_success:
        campaign = None
        if args.campaign:
            try:
                campaign = load_campaign(args.campaign)
            except CampaignError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
        return (
            0
            if summary_file_is_success(
                args.is_success,
                campaign,
                profile=args.profile,
                workload=args.workload,
                run_kind=args.run_kind,
            )
            else 1
        )
    if args.refresh_failures_only:
        if not args.summaries_dir or not args.failures_file:
            parser.error("--refresh-failures-only needs --summaries-dir and --failures-file")
        campaign = None
        if args.campaign:
            try:
                campaign = load_campaign(args.campaign)
            except CampaignError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
        failures = refresh_failures(
            args.summaries_dir,
            args.failures_file,
            campaign=campaign,
            machine=args.machine,
        )
        print(f"failures: {len(failures)}")
        return 0
    required = ["campaign", "profile", "raw_dir", "config", "summaries_dir"]
    missing = [name for name in required if not getattr(args, name)]
    if missing:
        parser.error(f"missing arguments: {missing}")
    try:
        campaign = load_campaign(args.campaign)
        devices = (
            [item.strip() for item in args.devices.split(",") if item.strip()]
            if args.devices
            else resolve_profile_devices(campaign, args.profile)
        )
        summaries = summarize_run(
            campaign=campaign,
            machine=args.machine,
            profile=args.profile,
            raw_dir=args.raw_dir,
            config_path=args.config,
            summaries_dir=args.summaries_dir,
            devices=devices,
            git_sha=args.git_sha,
            run_timestamp=args.run_timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            exit_code=args.exit_code,
            npu_samples=args.npu_samples,
            npu_before=args.npu_before,
            npu_after=args.npu_after,
            log_file=args.log_file,
            timing_file=args.timing_file,
            failures_file=args.failures_file,
            run_kind=args.run_kind,
            run_id=args.run_id,
        )
    except (CampaignError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for summary in summaries:
        print(
            f"summary {summary['profile']}/{summary['workload']}: {summary['status']} ({summary.get('error') or 'ok'})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
