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
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .campaign import CampaignError, load_campaign
from .setup_env import (
    read_setup_state,
    runtime_version_warning,
    select_runtime_version,
)

ENV_KEYS = (
    "VLLM_WORKER_MULTIPROC_METHOD",
    "PYTORCH_NPU_ALLOC_CONF",
)
PUBLIC_ENV_KEYS = ENV_KEYS
OMITTED_ENV_KEYS = (
    "ASCEND_RT_VISIBLE_DEVICES",
    "HF_ENDPOINT",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "VLLM_OMNI_STORAGE_PATH",
    "MACHINE",
    "REPO_DIR",
    "DEVICES",
    "DEVICES_TP1",
    "DEVICES_TP2",
    "DEVICES_SP2",
    "DEVICES_SP4",
    "PYTHON_BIN",
)


def public_env_values(environ: Mapping[str, str]) -> dict[str, str]:
    """Return only the public runtime variables allowed in recipe output."""
    return {key: str(environ[key]) for key in ENV_KEYS if environ.get(key) is not None}


def omitted_env_key_names(environ: Mapping[str, str]) -> list[str]:
    """Return names (never values) of internal variables omitted from environment.json."""
    return sorted(key for key in OMITTED_ENV_KEYS if environ.get(key) is not None)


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
        "python": _version_from_module(python_bin, "import platform; print(platform.python_version())"),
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
        "triton_ascend": _version_from_module(
            python_bin,
            "import importlib.metadata as m\n"
            "try:\n    print(m.version('triton-ascend'))\n"
            "except Exception:\n"
            "    try:\n        import triton_ascend; print(getattr(triton_ascend, '__version__', ''))\n"
            "    except Exception:\n        pass",
        ),
    }


_RUNTIME_PROBE = r"""
import importlib.metadata as metadata
import json
from pathlib import Path

info = {}
try:
    info["metadata_version"] = metadata.version("vllm-omni")
except Exception as exc:
    info["metadata_version_error"] = str(exc)
try:
    dist = metadata.distribution("vllm-omni")
    info["direct_url_text"] = dist.read_text("direct_url.json")
    version_text = None
    for file_entry in dist.files or []:
        if str(file_entry).replace("\\", "/").endswith("vllm_omni/_version.py"):
            try:
                version_text = dist.locate_file(file_entry).read_text(encoding="utf-8")
            except Exception:
                pass
            break
    if version_text:
        info["version_file_text"] = version_text
except Exception as exc:
    info["distribution_error"] = str(exc)
try:
    import vllm_omni

    info["module_version"] = getattr(vllm_omni, "__version__", None)
    info["module_file"] = getattr(vllm_omni, "__file__", None)
except Exception as exc:
    info["module_error"] = str(exc)
if not info.get("version_file_text") and info.get("module_file"):
    try:
        version_path = Path(str(info["module_file"])).resolve().parent / "_version.py"
        if version_path.is_file():
            info["version_file_text"] = version_path.read_text(encoding="utf-8")
    except Exception:
        pass
print(json.dumps(info))
"""


def _nearest_git_root(start: Path) -> Path | None:
    try:
        current = start.resolve()
    except OSError:
        current = start
    if not current.is_dir():
        current = current.parent
    for directory in (current, *current.parents):
        if (directory / ".git").exists():
            return directory
    return None


def parse_direct_url_commit(text: str | None) -> str | None:
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, Mapping):
        return None
    vcs_info = data.get("vcs_info")
    if isinstance(vcs_info, Mapping):
        commit = vcs_info.get("commit_id")
        if isinstance(commit, str) and commit.strip():
            return commit.strip()
    return None


def parse_version_file_commit(text: str | None) -> str | None:
    if not text:
        return None
    patterns = (
        r"""__commit_id__\s*=\s*['"]([0-9a-fA-F]{7,40})['"]""",
        r"""commit_id\s*=\s*['"]([0-9a-fA-F]{7,40})['"]""",
        r"""(?:__version__|version)\s*=\s*['"][^'"]*\+g([0-9a-fA-F]{7,40})['"]""",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def resolve_vllm_omni_runtime(payload: Mapping[str, Any]) -> dict[str, str | None]:
    """Resolve runtime vllm_omni version, commit and exact tag from a probe payload."""
    version_text = select_runtime_version(payload)
    module_file = payload.get("module_file")
    git_root = _nearest_git_root(Path(str(module_file))) if module_file else None
    commit: str | None = None
    tag = "untagged"
    if git_root is not None:
        commit = _sh(["git", "-C", str(git_root), "rev-parse", "HEAD"])
        exact_tag = _sh(["git", "-C", str(git_root), "describe", "--tags", "--exact-match", "HEAD"])
        if exact_tag:
            tag = exact_tag
    if not commit:
        commit = parse_direct_url_commit(payload.get("direct_url_text"))
    if not commit:
        commit = parse_version_file_commit(payload.get("version_file_text"))
    return {
        "version": version_text,
        "commit": commit or "not determined",
        "tag": tag,
    }


def collect_vllm_omni_runtime(python_bin: str) -> dict[str, str | None]:
    # Probe outside the checkout so a workspace source tree (without
    # _version.py/.git metadata of the image install) cannot shadow the runtime
    # package installed in the image.
    output = _sh(
        [python_bin, "-c", _RUNTIME_PROBE],
        cwd=tempfile.gettempdir(),
        timeout=120,
    )
    payload: dict[str, Any] = {}
    if output:
        try:
            loaded = json.loads(output)
        except json.JSONDecodeError:
            loaded = {}
        if isinstance(loaded, dict):
            payload = loaded
    return resolve_vllm_omni_runtime(payload)


def collect_runner_vllm_omni_file(python_bin: str, repo_dir: str | Path) -> str | None:
    """Record what pytest/runner imports when started from REPO_DIR (read-only fact)."""
    output = _sh(
        [python_bin, "-c", "import vllm_omni; print(getattr(vllm_omni, '__file__', '') or '')"],
        cwd=repo_dir,
        timeout=120,
    )
    if not output:
        return None
    value = output.strip()
    return value or None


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


_REGISTRY_ACCEPT_HEADER = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.docker.distribution.manifest.v2+json, "
    "application/vnd.oci.image.manifest.v1+json"
)


def parse_image_reference(tag: str | None) -> tuple[str, str, str] | None:
    """Split registry/repository:tag into (registry, repository, tag)."""
    if not isinstance(tag, str):
        return None
    reference = tag.strip()
    last_slash = reference.rfind("/")
    last_colon = reference.rfind(":")
    if last_colon <= last_slash or last_colon == len(reference) - 1:
        return None
    name = reference[:last_colon]
    tag_part = reference[last_colon + 1 :]
    if "/" not in name:
        return None
    registry, repository = name.split("/", 1)
    if not registry or not repository or not tag_part:
        return None
    return registry, repository, tag_part


def image_manifest_url(tag: str | None) -> str | None:
    """Build the registry manifest URL for an image tag like quay.io/org/repo:tag."""
    parsed = parse_image_reference(tag)
    if parsed is None:
        return None
    registry, repository, tag_part = parsed
    return f"https://{registry}/v2/{repository}/manifests/{tag_part}"


def parse_docker_content_digest(header_text: str | None) -> str | None:
    """Extract Docker-Content-Digest (sha256:...) from HTTP response headers."""
    if not isinstance(header_text, str):
        return None
    for line in header_text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        if ":" not in line:
            continue
        name, _, value = line.partition(":")
        if name.strip().lower() != "docker-content-digest":
            continue
        candidate = value.strip()
        if len(candidate) >= 2 and candidate[0] == candidate[-1] == '"':
            candidate = candidate[1:-1].strip()
        match = re.fullmatch(r"sha256:([0-9a-fA-F]{64})", candidate, flags=re.IGNORECASE)
        if match:
            return f"sha256:{match.group(1).lower()}"
    return None


def _curl_manifest_headers(url: str, *, timeout: int = 20) -> str | None:
    cmd = [
        "curl",
        "-fsS",
        "-m",
        str(timeout),
        "-I",
        "-H",
        f"Accept: {_REGISTRY_ACCEPT_HEADER}",
        url,
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout + 10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def resolve_registry_image_digest(
    tag: str | None,
    *,
    header_fetcher: Callable[[str], str | None] | None = None,
) -> str | None:
    """Best-effort registry lookup returning registry/repo@sha256:... or None."""
    parsed = parse_image_reference(tag)
    url = image_manifest_url(tag)
    if parsed is None or url is None:
        return None
    fetcher = header_fetcher or _curl_manifest_headers
    try:
        header_text = fetcher(url)
    except Exception:
        return None
    digest = parse_docker_content_digest(header_text)
    if not digest:
        return None
    registry, repository, _ = parsed
    return f"{registry}/{repository}@{digest}"


def _collect_image(
    campaign: Mapping[str, Any],
    environ: Mapping[str, str],
    *,
    header_fetcher: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    meta_path = Path("/var/tmp/vllm-omni-image-metadata.json")
    metadata: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                metadata = loaded
        except (OSError, json.JSONDecodeError):
            metadata = {}
    metadata_repo_digests = metadata.get("repo_digests")
    if not isinstance(metadata_repo_digests, list):
        metadata_repo_digests = []
    env_repo_digest = str(environ.get("IMAGE_REPO_DIGEST") or "").strip()
    if env_repo_digest:
        repo_digests = [env_repo_digest]
    else:
        repo_digests = [str(item) for item in metadata_repo_digests]
    repo_tags = metadata.get("repo_tags")
    if not isinstance(repo_tags, list):
        repo_tags = []
    image_cfg = campaign.get("image")
    campaign_tag = str(image_cfg.get("tag")) if isinstance(image_cfg, Mapping) and image_cfg.get("tag") else None
    tag = environ.get("IMAGE") or campaign_tag or (repo_tags[0] if repo_tags else None)
    digest = environ.get("IMAGE_DIGEST")
    if not digest:
        for repo_digest in repo_digests:
            if isinstance(repo_digest, str) and "@sha256:" in repo_digest:
                digest = "sha256:" + repo_digest.split("@sha256:", 1)[1]
                break
    if not digest:
        registry_repo_digest = resolve_registry_image_digest(campaign_tag, header_fetcher=header_fetcher)
        if registry_repo_digest:
            digest = "sha256:" + registry_repo_digest.split("@sha256:", 1)[1]
            if not repo_digests:
                repo_digests = [registry_repo_digest]
            elif registry_repo_digest not in repo_digests:
                repo_digests.append(registry_repo_digest)
            print(
                f"image digest resolved from registry: {registry_repo_digest}; "
                f"verify on the host with: docker image inspect {campaign_tag} "
                "--format '{{index .RepoDigests 0}}'"
            )
    image_id = environ.get("IMAGE_ID") or metadata.get("id")
    return {
        "tag": tag,
        "digest": digest,
        "repo_digests": repo_digests,
        "repo_tags": [str(item) for item in repo_tags],
        "id": image_id,
    }


DEFAULT_CANN_ROOTS = ("/usr/local/Ascend", "/usr/local/ascend")
DEFAULT_CANN_VERSION_CFG = "/usr/local/Ascend/ascend-toolkit/latest/version.cfg"


def _natural_version_key(version: str) -> tuple[tuple[int, int | str], ...]:
    parts: list[tuple[int, int | str]] = []
    for token in re.findall(r"[0-9]+|[^0-9]+", version):
        if token.isdigit():
            parts.append((0, int(token)))
        else:
            parts.append((1, token.lower()))
    return tuple(parts)


def _parse_cann_version_cfg(text: str) -> str | None:
    running: str | None = None
    installed: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, rhs = stripped.partition("=")
        key = key.strip()
        rhs = rhs.strip()
        if not rhs.startswith("[") or "]" not in rhs:
            continue
        if "_" not in key or not (key.endswith("_running_version") or key.endswith("_installed_version")):
            continue
        inner = rhs[1 : rhs.rfind("]")]
        if ":" not in inner:
            continue
        value = inner.rsplit(":", 1)[1].strip()
        if not value:
            continue
        if key.endswith("_running_version"):
            if running is None:
                running = value
        elif installed is None:
            installed = value
    resolved = running or installed
    return f"CANN {resolved}" if resolved else None


def collect_cann_version(
    cann_roots: Sequence[str | Path] | None = None,
    toolkit_version_cfg: str | Path | None = None,
) -> str | None:
    """Collect the container CANN version without trusting a foreign toolkit file.

    Selection rules:
    1. Scan ``cann-*`` directories under the given roots (default
       /usr/local/Ascend and /usr/local/ascend) and return ``CANN <version>``
       for the version-highest directory by natural numeric sort (e.g.
       cann-9.10.0 > cann-9.3.0); ties pick the lexicographically last name.
    2. Otherwise parse ``runtime_running_version`` / ``runtime_installed_version``
       entries ``[...,:<version>]`` from version.cfg (running preferred).
    3. Otherwise return None (never treat a ``# version: 1.0`` header as CANN).
    """
    if cann_roots is None:
        roots = [Path(path) for path in DEFAULT_CANN_ROOTS]
    elif isinstance(cann_roots, (str, Path)):
        roots = [Path(cann_roots)]
    else:
        roots = [Path(path) for path in cann_roots]
    candidates: list[tuple[tuple[tuple[int, int | str], ...], str, str]] = []
    for root in roots:
        try:
            entries = sorted(root.iterdir(), key=lambda item: item.name)
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if not name.startswith("cann-"):
                continue
            version = name[len("cann-") :].strip()
            if not version or not entry.is_dir():
                continue
            candidates.append((_natural_version_key(version), version, str(entry)))
    if candidates:
        _key, version, _path = max(candidates, key=lambda item: (item[0], item[1], item[2]))
        return f"CANN {version}"
    cfg_path = Path(toolkit_version_cfg) if toolkit_version_cfg is not None else Path(DEFAULT_CANN_VERSION_CFG)
    try:
        cfg_text = cfg_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return _parse_cann_version_cfg(cfg_text)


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
    cann_version = collect_cann_version()
    versions = collect_versions(python_bin)
    vllm_runtime = collect_vllm_omni_runtime(python_bin)
    campaign_checkout_commit = _sh(["git", "-C", str(repo), "rev-parse", "HEAD"])
    campaign_checkout_branch = _sh(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"])
    setup_state_path = campaign_dir / str(campaign["results_dir"]) / machine / "setup_env.json"
    installed_by_setup = read_setup_state(setup_state_path)
    runner_vllm_omni = {
        "file": collect_runner_vllm_omni_file(python_bin, repo),
        "checkout_commit": campaign_checkout_commit,
    }
    environment = {
        "schema_version": 1,
        "slug": campaign["slug"],
        "machine": machine,
        "collected_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "installed_by_setup": installed_by_setup,
        "runner_vllm_omni": runner_vllm_omni,
        "hostname": platform.node(),
        "hardware": env.get("HARDWARE") or "Atlas 800I A3",
        "os": _os_label(),
        "python": versions["python"],
        "image": image,
        "cann_version": cann_version,
        "torch_npu": versions["torch_npu"],
        "torch": versions["torch"],
        "vllm": versions["vllm"],
        "vllm_ascend": versions["vllm_ascend"],
        "triton_ascend": versions["triton_ascend"],
        "vllm_omni_version": vllm_runtime["version"],
        "vllm_omni_commit": vllm_runtime["commit"],
        "vllm_omni_tag": vllm_runtime["tag"],
        "campaign_checkout_commit": campaign_checkout_commit,
        "campaign_checkout_branch": campaign_checkout_branch,
        "driver_version": driver_version,
        "driver_version_info": driver_info,
        "env": public_env_values(env),
        "env_omitted_keys": omitted_env_key_names(env),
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
        campaign = load_campaign(args.campaign)
    except (CampaignError, InputVerificationError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    campaign_dir = Path(args.campaign).resolve().parent
    out_path = campaign_dir / str(campaign["results_dir"]) / args.machine / "environment.json"
    print(f"wrote {out_path}")
    version_warning = runtime_version_warning(environment.get("vllm_omni_version"))
    if version_warning:
        print(version_warning, file=sys.stderr)
    if environment.get("cann_version") is None:
        print(
            "WARNING: CANN version was not collected from cann-* directories or ascend-toolkit/latest/version.cfg",
            file=sys.stderr,
        )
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
