# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resume planning for latency phases and isolated memory runs."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .campaign import (
    CampaignError,
    load_campaign,
    resolve_request_timeout,
    resolve_run_timeout,
    resolve_server_start_timeout,
    workload_map,
)
from .summarize import summary_file_is_success


@dataclass(frozen=True)
class LatencyPhasePlan:
    profile: str
    selected_workloads: tuple[str, ...]
    pending_workloads: tuple[str, ...]
    resumed: bool


@dataclass(frozen=True)
class MemoryRunPlan:
    profile: str
    workload: str


def _parse_only(only: Sequence[str] | None) -> list[str] | None:
    if not only:
        return None
    names: list[str] = []
    for item in only:
        for name in item.split(","):
            stripped = name.strip()
            if stripped and stripped not in names:
                names.append(stripped)
    return names or None


def _validate_only(campaign: Mapping[str, Any], only: list[str] | None) -> None:
    if not only:
        return
    known = workload_map(campaign)
    unknown = [name for name in only if name not in known]
    if unknown:
        raise CampaignError(f"unknown workload(s) in --only: {unknown}")


def latency_summary_path(results_root: str | Path, machine: str, profile: str, workload: str) -> Path:
    return Path(results_root) / machine / "summaries" / "latency" / profile / f"{workload}.json"


def memory_summary_path(results_root: str | Path, machine: str, profile: str, workload: str) -> Path:
    return Path(results_root) / machine / "summaries" / "memory" / profile / f"{workload}.json"


def latency_phase_plans(
    campaign: Mapping[str, Any],
    profiles: Sequence[str],
    *,
    only: Sequence[str] | None = None,
    force: bool = False,
    results_root: str | Path,
    machine: str,
) -> list[LatencyPhasePlan]:
    """Return one plan per profile that still has pending/failed latency workloads."""
    only_names = _parse_only(only)
    _validate_only(campaign, only_names)
    all_names = [str(w["name"]) for w in campaign["workloads"]]
    selected = [name for name in all_names if not only_names or name in only_names]
    plans: list[LatencyPhasePlan] = []
    for profile in profiles:
        if profile not in campaign["profiles"]:
            raise CampaignError(f"unknown profile {profile!r}; available: {list(campaign['profiles'])}")
        pending: list[str] = []
        for name in selected:
            path = latency_summary_path(results_root, machine, profile, name)
            if force or not summary_file_is_success(path, campaign, profile=profile, workload=name, run_kind="latency"):
                pending.append(name)
        if pending:
            plans.append(
                LatencyPhasePlan(
                    profile=profile,
                    selected_workloads=tuple(selected),
                    pending_workloads=tuple(pending),
                    resumed=len(pending) < len(selected),
                )
            )
    return plans


def memory_run_plans(
    campaign: Mapping[str, Any],
    profiles: Sequence[str],
    *,
    only: Sequence[str] | None = None,
    force: bool = False,
    results_root: str | Path,
    machine: str,
) -> list[MemoryRunPlan]:
    """Return one fresh-service memory run per profile x pending memory_table workload."""
    only_names = _parse_only(only)
    _validate_only(campaign, only_names)
    memory_names = [str(name) for name in campaign["memory_table"] if not only_names or str(name) in only_names]
    plans: list[MemoryRunPlan] = []
    for profile in profiles:
        if profile not in campaign["profiles"]:
            raise CampaignError(f"unknown profile {profile!r}; available: {list(campaign['profiles'])}")
        for name in memory_names:
            path = memory_summary_path(results_root, machine, profile, name)
            if force or not summary_file_is_success(path, campaign, profile=profile, workload=name, run_kind="memory"):
                plans.append(MemoryRunPlan(profile=profile, workload=name))
    return plans


def timeout_values(
    campaign: Mapping[str, Any], workload_names: Sequence[str] | None = None
) -> tuple[float, float, float]:
    server_start_s = resolve_server_start_timeout(campaign)
    request_s = resolve_request_timeout(campaign, list(workload_names or []))
    run_s = resolve_run_timeout(campaign)
    return server_start_s, request_s, run_s


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["latency", "memory", "timeouts"], required=True)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--machine", default="a3")
    parser.add_argument("--profile", action="append", default=None)
    parser.add_argument("--only", action="append", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--format", choices=["lines", "comma"], default="lines")
    parser.add_argument("--workloads", default="")
    args = parser.parse_args(argv)
    try:
        campaign = load_campaign(args.campaign)
        if args.mode == "timeouts":
            names = [item.strip() for item in args.workloads.split(",") if item.strip()]
            server_start_s, request_s, run_s = timeout_values(campaign, names)
            print(f"{server_start_s:g} {request_s:g} {run_s:g}")
            return 0
        profiles = args.profile or list(campaign["profiles"].keys())
        results_root = (
            Path(args.results_root)
            if args.results_root
            else Path(args.campaign).resolve().parent / campaign["results_dir"]
        )
        if args.mode == "latency":
            plans = latency_phase_plans(
                campaign,
                profiles,
                only=args.only,
                force=args.force,
                results_root=results_root,
                machine=args.machine,
            )
            names = [name for plan in plans for name in plan.pending_workloads]
        else:
            memory_plans = memory_run_plans(
                campaign,
                profiles,
                only=args.only,
                force=args.force,
                results_root=results_root,
                machine=args.machine,
            )
            names = [plan.workload for plan in memory_plans]
    except CampaignError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.format == "comma":
        print(",".join(names))
    else:
        for name in names:
            print(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
