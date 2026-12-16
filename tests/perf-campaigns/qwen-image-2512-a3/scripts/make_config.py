#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generate run_diffusion_benchmark.py configs from campaign.json."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lib.campaign import PROFILE_ORDER, CampaignError, load_campaign  # noqa: E402
from lib.configs import build_config, write_config  # noqa: E402


def _parse_only(values: Sequence[str] | None) -> list[str] | None:
    if not values:
        return None
    names: list[str] = []
    for value in values:
        for item in value.split(","):
            name = item.strip()
            if name and name not in names:
                names.append(name)
    return names or None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default=None)
    parser.add_argument("--machine", default=os.environ.get("MACHINE", "a3"))
    parser.add_argument("--profile", default="all", help="tp1, tp2, sp2, sp4, comma list, or all")
    parser.add_argument("--run-kind", choices=["latency", "memory"], default="latency")
    parser.add_argument("--only", action="append", help="only generate the named workload(s), comma separated")
    parser.add_argument("--smoke", action="store_true", help="generate the TP1 smoke config")
    parser.add_argument("--out", default=None, help="output file (single profile only)")
    args = parser.parse_args(argv)
    campaign_path = Path(args.campaign) if args.campaign else SCRIPTS_DIR.parent / "campaign.json"
    try:
        campaign = load_campaign(campaign_path)
        campaign_dir = SCRIPTS_DIR.parent
        only = _parse_only(args.only)
        if args.smoke:
            profile = str(campaign["smoke"]["profile"]) if args.profile == "all" else args.profile
            config = build_config(campaign, profile, args.machine, only=only, smoke=True)
            out_path = (
                Path(args.out)
                if args.out
                else campaign_dir / campaign["results_dir"] / args.machine / "configs" / "smoke.json"
            )
            write_config(config, out_path)
            print(f"wrote {out_path}: {len(config)} case(s), {len(config[0]['benchmark_params'])} workload(s)")
            return 0
        if args.profile == "all":
            profiles = [name for name in PROFILE_ORDER if name in campaign["profiles"]]
        else:
            profiles = [item.strip() for item in args.profile.split(",") if item.strip()]
            if not profiles:
                raise CampaignError("--profile must name at least one profile")
            for profile in profiles:
                if profile not in campaign["profiles"]:
                    raise CampaignError(f"unknown profile {profile!r}; available: {list(campaign['profiles'])}")
        if args.out and len(profiles) != 1:
            raise CampaignError("--out requires a single --profile")
        for profile in profiles:
            config = build_config(campaign, profile, args.machine, only=only, run_kind=args.run_kind)
            default_name = f"{profile}.json"
            if args.run_kind == "memory":
                if not only:
                    raise CampaignError("--run-kind memory requires --only")
                workload_name = only[0]
                default_name = f"memory__{profile}__{workload_name}.json"
            out_path = (
                Path(args.out)
                if args.out
                else campaign_dir / campaign["results_dir"] / args.machine / "configs" / default_name
            )
            write_config(config, out_path)
            print(f"wrote {out_path}: {len(config)} case(s), {len(config[0]['benchmark_params'])} workload(s)")
    except CampaignError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
