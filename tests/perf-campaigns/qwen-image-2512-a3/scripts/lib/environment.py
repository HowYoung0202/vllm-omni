# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Collect the environment fingerprint, verify inputs and resolve the model snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .campaign import CampaignError, load_campaign

ENV_KEYS = (
    "VLLM_WORKER_MULTIPROC_METHOD",
    "PYTORCH_NPU_ALLOC_CONF",
    "ASCEND_RT_VISIBLE_DEVICES",
    "HF_ENDPOINT",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "VLLM_OMNI_STORAGE_PATH",
    "MACHINE",
    "REPO_DIR",
)


class InputVerificationError(ValueError):
    """Raised when an input file is missing or does not match SHA256SUMS.txt."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_inputs(campaign_dir: str | Path, campaign: Mapping[str, Any]) -> list[dict[str, Any]]:
    inputs_dir = Path(campaign_dir) / str(campaign["inputs_dir"])
    sums_path = Path(campaign_dir) / str(campaign["assets_dir"]) / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise InputVerificationError(f"missing input checksum file: {sums_path}")
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for line_no, raw_line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        match = re.match(r"^([0-9a-f]{64})\s+\*?(.+)$", line)
        if match is None:
            errors.append(f"{sums_path}:{line_no}: malformed SHA256SUMS line: {raw_line!r}")
            continue
        expected, rel_path = match.groups()
        target = inputs_dir / rel_path
        if not target.is_file():
            errors.append(f"{rel_path}: file missing")
            continue
        actual = sha256_file(target)
        ok = actual == expected
        if not ok:
            errors.append(f"{rel_path}: sha256 mismatch (expected {expected}, got {actual})")
        records.append({"path": rel_path, "sha256_actual": actual, "sha256_expected": expected, "ok": ok})
    if errors:
        raise InputVerificationError("; ".join(errors))
    if not records:
        raise InputVerificationError(f"no input checksums found in {sums_path}")
    return records


def parse_driver_version(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("version="):
            value = stripped.split("=", 1)[1].strip()
            if value:
                return value
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _sh(cmd: Sequence[str], *, cwd: str | Path | None = None, timeout: int = 60) -> str | None:
    try:
        completed = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = completed.stdout.strip()
    return output if completed.returncode == 0 and output else None


def _read_text(path: str | Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _version_from_module(python_bin: str, statement: str) -> str | None:
    return _sh([python_bin, "-c", statement], timeout=120)


def collect_versions(python_bin: str) -> dict[str, Any]:
    return {
        "torch_npu": _version_from_module(python_bin, "import torch_npu; print(torch_npu.__version__)"),
        "torch": _version_from_module(python_bin, "import torch; print(torch.__version__)"),
        "vllm": _version_from_module(python_bin, "import vllm; print(vllm.__version__)"),
        "vllm_ascend": _version_from_module(
            python_bin,
            "import importlib.metadata as m\n"
            "try:\n    print(m.version('vllm-ascend'))\n"
            "except Exception:\n"
            "    try:\n        import vllm_ascend; print(getattr(vllm_ascend, '__version__', ''))\n"
            "    except Exception:\n        pass",
        ),
        "vllm_omni_version": _version_from_module(
            python_bin, "import vllm_omni; print(getattr(vllm_omni, '__version__', ''))"
        ),
    }


def resolve_model_snapshot(campaign: Mapping[str, Any], environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    env = os.environ if environ is None else environ
    model = campaign["model"]
    hf_id = str(model["hf_id"])
    revision = str(model["revision"])
    local_path = str(model.get("local_path") or "").strip()
    if local_path:
        target = Path(local_path)
        return {
            "source": "local_path",
            "hf_id": hf_id,
            "revision": revision,
            "local_path": local_path,
            "snapshot_dir": str(target.resolve()) if target.exists() else None,
            "found": target.exists(),
            "revision_verified": target.exists(),
        }
    cache_root = (
        env.get("HF_HUB_CACHE")
        or env.get("HUGGINGFACE_HUB_CACHE")
        or (str(Path(env["HF_HOME"]) / "hub") if env.get("HF_HOME") else None)
        or str(Path.home() / ".cache" / "huggingface" / "hub")
    )
    repo_dir = Path(cache_root) / ("models--" + hf_id.replace("/", "--"))
    snapshots_dir = repo_dir / "snapshots"
    expected = snapshots_dir / revision
    others: list[str] = []
    if snapshots_dir.is_dir():
        others = sorted(child.name for child in snapshots_dir.iterdir() if child.is_dir())
    found = expected.is_dir()
    return {
        "source": "hf_cache",
        "hf_id": hf_id,
        "revision": revision,
        "cache_root": str(Path(cache_root).resolve()) if Path(cache_root).exists() else str(cache_root),
        "expected_dir": str(expected),
        "snapshot_dir": str(expected.resolve()) if found else None,
        "found": found,
        "revision_verified": found,
        "other_snapshots": others,
    }


def _collect_image(campaign: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    meta_path = Path("/var/tmp/vllm-omni-image-metadata.json")
    metadata: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                metadata = loaded
        except (OSError, json.JSONDecodeError):
            metadata = {}
    repo_digests = metadata.get("repo_digests")
    if not isinstance(repo_digests, list):
        repo_digests = []
    if not repo_digests and environ.get("IMAGE_REPO_DIGEST"):
        repo_digests = [environ["IMAGE_REPO_DIGEST"]]
    repo_tags = metadata.get("repo_tags")
    if not isinstance(repo_tags, list):
        repo_tags = []
    tag = environ.get("IMAGE") or campaign.get("image", {}).get("tag") or (repo_tags[0] if repo_tags else None)
    digest = environ.get("IMAGE_DIGEST")
    if not digest:
        for repo_digest in repo_digests:
            if isinstance(repo_digest, str) and "@sha256:" in repo_digest:
                digest = "sha256:" + repo_digest.split("@sha256:", 1)[1]
                break
    image_id = environ.get("IMAGE_ID") or metadata.get("id")
    return {
        "tag": tag,
        "digest": digest,
        "repo_digests": [str(item) for item in repo_digests],
        "repo_tags": [str(item) for item in repo_tags],
        "id": image_id,
    }


def _os_label() -> str:
    content = _read_text("/etc/os-release")
    if content:
        for line in content.splitlines():
            if line.startswith("PRETTY_NAME="):
                value = line.split("=", 1)[1].strip().strip('"')
                if value:
                    return value
    return f"{platform.system()} {platform.release()}".strip()


def collect_environment(
    *,
    campaign_path: str | Path,
    repo_dir: str | Path,
    machine: str,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    env = dict(os.environ if environ is None else environ)
    campaign_file = Path(campaign_path)
    campaign = load_campaign(campaign_file)
    campaign_dir = campaign_file.resolve().parent
    repo = Path(repo_dir).resolve()
    inputs = verify_inputs(campaign_dir, campaign)
    python_bin = env.get("PYTHON_BIN") or sys.executable
    image = _collect_image(campaign, env)
    driver_info = _read_text("/usr/local/Ascend/driver/version.info")
    driver_version = parse_driver_version(driver_info) if driver_info else None
    cann_version = _sh(["bash", "-c", "cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg 2>/dev/null | head -1"])
    if not cann_version:
        cann_version = _read_text("/usr/local/Ascend/ascend-toolkit/latest/version.cfg")
    versions = collect_versions(python_bin)
    vllm_omni_commit = _sh(["git", "-C", str(repo), "rev-parse", "HEAD"])
    vllm_omni_tag = _sh(["git", "-C", str(repo), "describe", "--tags", "--exact-match", "HEAD"])
    if not vllm_omni_tag:
        vllm_omni_tag = _sh(["git", "-C", str(repo), "describe", "--tags", "--abbrev=0"])
    vllm_omni_branch = _sh(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"])
    environment = {
        "schema_version": 1,
        "slug": campaign["slug"],
        "machine": machine,
        "collected_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": platform.node(),
        "hardware": env.get("HARDWARE") or "Atlas 800I A3",
        "os": _os_label(),
        "image": image,
        "cann_version": cann_version,
        "torch_npu": versions["torch_npu"],
        "torch": versions["torch"],
        "vllm": versions["vllm"],
        "vllm_ascend": versions["vllm_ascend"],
        "vllm_omni_version": versions["vllm_omni_version"],
        "vllm_omni_commit": vllm_omni_commit,
        "vllm_omni_tag": vllm_omni_tag or "untagged",
        "vllm_omni_branch": vllm_omni_branch,
        "driver_version": driver_version,
        "driver_version_info": driver_info,
        "env": {key: env[key] for key in ENV_KEYS if env.get(key) is not None},
        "inputs_verified": inputs,
        "model_snapshot": resolve_model_snapshot(campaign, env),
    }
    out_path = campaign_dir / str(campaign["results_dir"]) / machine / "environment.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(environment, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return environment


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--machine", default="a3")
    parser.add_argument(
        "--require-snapshot",
        action="store_true",
        help="fail after writing environment.json when the pinned model revision snapshot is not verified",
    )
    args = parser.parse_args(argv)
    try:
        environment = collect_environment(
            campaign_path=args.campaign,
            repo_dir=args.repo_dir,
            machine=args.machine,
        )
    except (CampaignError, InputVerificationError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    campaign_dir = Path(args.campaign).resolve().parent
    out_path = campaign_dir / "results" / args.machine / "environment.json"
    print(f"wrote {out_path}")
    snapshot = environment["model_snapshot"]
    if snapshot.get("revision_verified"):
        print(f"model snapshot verified: {snapshot.get('snapshot_dir')}")
        return 0
    print(
        f"WARNING: model snapshot for revision {snapshot.get('revision')} not found "
        f"under {snapshot.get('cache_root') or snapshot.get('local_path')}",
        file=sys.stderr,
    )
    if args.require_snapshot:
        print(
            f"ERROR: model revision {snapshot.get('revision')} is not verified in the HF cache after smoke",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
