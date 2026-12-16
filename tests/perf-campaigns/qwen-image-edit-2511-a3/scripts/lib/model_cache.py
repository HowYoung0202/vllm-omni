# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolve or download the pinned model snapshot before running a campaign."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .campaign import CampaignError, load_campaign


def decide_model_fetch(model: Mapping[str, Any], *, cached_snapshot: str | None = None) -> dict[str, Any]:
    """Pure decision for local_path / cached snapshot / online download."""
    local_path = str(model.get("local_path") or "").strip()
    if local_path:
        return {
            "action": "local_path",
            "repo_id": None,
            "revision": None,
            "snapshot_dir": local_path,
            "message": f"使用本地模型路径: {local_path}",
        }
    repo_id = str(model["hf_id"])
    revision = str(model["revision"])
    if cached_snapshot:
        return {
            "action": "cached",
            "repo_id": repo_id,
            "revision": revision,
            "snapshot_dir": cached_snapshot,
            "message": f"model revision is already cached: {cached_snapshot}",
        }
    return {
        "action": "download",
        "repo_id": repo_id,
        "revision": revision,
        "snapshot_dir": None,
        "message": f"model {repo_id} revision {revision} is not cached; downloading",
    }


def fetch_model(
    campaign: Mapping[str, Any],
    *,
    snapshot_download: Callable[..., str] | None = None,
    echo: Callable[[str], None] = print,
    error: Callable[[str], None] | None = None,
) -> int:
    """Resolve the model snapshot, downloading it only when no cached snapshot exists."""
    error_fn = error or (lambda text: print(text, file=sys.stderr))
    model = campaign["model"]
    local_decision = decide_model_fetch(model)
    if local_decision["action"] == "local_path":
        echo(local_decision["message"])
        return 0
    if snapshot_download is None:
        try:
            import huggingface_hub
        except ImportError as exc:
            error_fn(f"ERROR: huggingface_hub is not available: {exc}")
            return 1
        snapshot_download = huggingface_hub.snapshot_download

    repo_id = str(local_decision["repo_id"])
    revision = str(local_decision["revision"])
    cached_snapshot: str | None = None
    try:
        resolved = snapshot_download(repo_id=repo_id, revision=revision, local_files_only=True)
    except Exception:
        resolved = None
    if resolved:
        cached_snapshot = str(resolved)
    decision = decide_model_fetch(model, cached_snapshot=cached_snapshot)
    if decision["action"] == "cached":
        echo(decision["message"])
        echo(f"snapshot path: {decision['snapshot_dir']}")
        return 0
    echo(f"Downloading model {repo_id} revision {revision} ...")
    try:
        snapshot_dir = snapshot_download(repo_id=repo_id, revision=revision)
    except Exception as exc:
        error_fn(f"ERROR: model download failed for {repo_id}@{revision}: {type(exc).__name__}: {exc}")
        return 1
    if not snapshot_dir:
        error_fn(f"ERROR: model download for {repo_id}@{revision} returned no snapshot path")
        return 1
    echo(f"Model download complete: {snapshot_dir}")
    echo(f"snapshot path: {snapshot_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    args = parser.parse_args(argv)
    try:
        campaign = load_campaign(args.campaign)
    except CampaignError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return fetch_model(campaign)


if __name__ == "__main__":
    sys.exit(main())
