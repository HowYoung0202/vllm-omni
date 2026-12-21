# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build the reviewer evidence bundle (manifest + tar.gz + .sha256)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .campaign import CampaignError, load_campaign, run_counts
from .environment import sha256_file

_SKIP_NAMES = {"__pycache__", ".DS_Store"}
_RAW_SKIP_DIRS = {"storage"}


class EvidenceError(RuntimeError):
    """Raised when required evidence inputs are missing."""


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _copy_tree(src: Path, dst: Path, *, skip_dirs: set[str] | None = None) -> None:
    if not src.is_dir():
        return
    skip = skip_dirs or set()
    for path in sorted(src.rglob("*")):
        if path.is_dir():
            continue
        rel = path.relative_to(src)
        if any(part in _SKIP_NAMES or part in skip for part in rel.parts):
            continue
        if path.suffix == ".pyc":
            continue
        _copy_file(path, dst / rel)


def _copy_samples(src: Path, dst: Path, *, max_samples_per_cell: int | None) -> None:
    if not src.is_dir():
        return
    if max_samples_per_cell is None:
        _copy_tree(src, dst)
        return
    by_dir: dict[Path, list[Path]] = {}
    for path in sorted(src.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(src)
        if any(part in _SKIP_NAMES for part in rel.parts):
            continue
        if path.suffix == ".pyc":
            continue
        by_dir.setdefault(path.parent.relative_to(src), []).append(path)
    for dir_rel in sorted(by_dir):
        files = sorted(by_dir[dir_rel], key=lambda path: (path.name, path.relative_to(src).as_posix()))
        for path in files[:max_samples_per_cell]:
            _copy_file(path, dst / path.relative_to(src))


def _git(repo: Path, args: Sequence[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True, encoding="utf-8", stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _hash_entries(stage: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(stage.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(stage).as_posix()
        if rel == "manifest.json":
            continue
        entries.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return entries


def build_evidence(
    *,
    campaign_path: str | Path,
    repo_dir: str | Path,
    machine: str,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    campaign_file = Path(campaign_path).resolve()
    campaign_dir = campaign_file.parent
    repo = Path(repo_dir).resolve()
    campaign = load_campaign(campaign_file)
    results = campaign_dir / str(campaign["results_dir"]) / machine
    env_path = results / "environment.json"
    if not env_path.is_file():
        raise EvidenceError(f"missing environment.json: {env_path} (run collect_env.sh first)")
    try:
        environment = json.loads(env_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"invalid environment.json: {exc}") from exc
    if not isinstance(environment, dict):
        raise EvidenceError("environment.json must contain a JSON object")
    recipe_path = repo / str(campaign["recipe"])
    if not recipe_path.is_file():
        raise EvidenceError(f"missing recipe: {recipe_path}")

    date_tag = datetime.now().strftime("%Y%m%d")
    archive_name = f"evidence-{campaign['slug']}-{date_tag}.tar.gz"
    output_dir = Path(out_dir).resolve() if out_dir else campaign_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / archive_name
    sha_path = output_dir / f"{archive_name}.sha256"

    with tempfile.TemporaryDirectory(prefix="evidence_stage_") as tmp:
        stage = Path(tmp) / f"evidence-{campaign['slug']}-{date_tag}"
        stage.mkdir(parents=True, exist_ok=True)
        _copy_file(campaign_file, stage / "campaign.json")
        _copy_file(env_path, stage / "environment.json")
        failures = results / "failures.json"
        if failures.is_file():
            _copy_file(failures, stage / "failures.json")
        for name in ("configs", "logs", "summaries", "npu", "timings"):
            _copy_tree(results / name, stage / name)
        _copy_samples(
            results / "samples",
            stage / "samples",
            max_samples_per_cell=campaign.get("max_samples_per_cell"),
        )
        _copy_tree(results / "raw", stage / "raw", skip_dirs=_RAW_SKIP_DIRS)
        _copy_tree(results / "smoke", stage / "smoke")
        _copy_tree(campaign_dir / str(campaign["inputs_dir"]), stage / "inputs")
        _copy_file(recipe_path, stage / "recipe.md")

        raw_image = environment.get("image")
        image: Mapping[str, Any] = raw_image if isinstance(raw_image, Mapping) else {}
        git_sha = _git(repo, ["rev-parse", "HEAD"])
        manifest = {
            "schema_version": 1,
            "slug": campaign["slug"],
            "machine": machine,
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": git_sha,
            "git_branch": _git(repo, ["rev-parse", "--abbrev-ref", "HEAD"]),
            "image_digest": image.get("digest"),
            "image_tag": image.get("tag"),
            "model": {
                "hf_id": campaign["model"]["hf_id"],
                "revision": campaign["model"]["revision"],
                "local_path": campaign["model"].get("local_path") or None,
            },
            "model_revision": campaign["model"]["revision"],
            "model_snapshot": environment.get("model_snapshot"),
            "matrix": {
                "task": campaign["task"],
                "endpoint": campaign["endpoint"],
                "generation": campaign["generation"],
                "timeouts": campaign["timeouts"],
                "memory_run": campaign["memory_run"],
                "profiles": {
                    name: {
                        "device_count": cfg["device_count"],
                        "serve_args": cfg["serve_args"],
                    }
                    for name, cfg in campaign["profiles"].items()
                },
                "workloads": campaign["workloads"],
                "memory_table": campaign["memory_table"],
                "sample_workloads": campaign["sample_workloads"],
                "max_samples_per_cell": campaign.get("max_samples_per_cell"),
                "counts": run_counts(campaign),
            },
            "files": _hash_entries(stage),
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        files_to_pack = sorted(path for path in stage.rglob("*") if path.is_file())
        with tarfile.open(archive_path, "w:gz") as tar:
            for path in files_to_pack:
                arcname = f"{stage.name}/{path.relative_to(stage).as_posix()}"
                tar.add(path, arcname=arcname, recursive=False)
    digest = sha256_file(archive_path)
    sha_path.write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    return archive_path, sha_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--machine", default="a3")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    try:
        archive_path, sha_path = build_evidence(
            campaign_path=args.campaign,
            repo_dir=args.repo_dir,
            machine=args.machine,
            out_dir=args.out_dir,
        )
    except (CampaignError, EvidenceError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"evidence archive: {archive_path}")
    print(f"evidence checksum: {sha_path}")
    print(sha_path.read_text(encoding="utf-8").strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
