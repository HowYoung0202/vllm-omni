# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Runtime vLLM-Omni probe and setup decision logic for setup_env.sh."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

RUNTIME_VERSION_BASE = "0.34.0"
EXACT_RUNTIME_VERSIONS = ("0.34.0", "v0.34.0")
_VARIANT_PATTERNS = (
    re.compile(r"^0\.34\.0\+[A-Za-z0-9][A-Za-z0-9._-]*$"),
    re.compile(r"^0\.34\.0\.post[0-9]+(?:\+[A-Za-z0-9][A-Za-z0-9._-]*)?$"),
)
EXIT_SKIP = 0
EXIT_INSTALL = 10
EXIT_ERROR = 1

_PROBE_SCRIPT = r"""
import json

try:
    import importlib.metadata as metadata

    info = {"metadata_version": metadata.version("vllm-omni")}
except Exception as exc:
    info = {"metadata_version": None, "metadata_error": f"{type(exc).__name__}: {exc}"}

try:
    import vllm_omni

    info.update(
        {
            "importable": True,
            "module_version": getattr(vllm_omni, "__version__", ""),
            "file": getattr(vllm_omni, "__file__", None),
            "error": None,
        }
    )
except Exception as exc:
    info.update(
        {
            "importable": False,
            "module_version": None,
            "file": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    )
print(json.dumps(info))
"""


def select_runtime_version(payload: Mapping[str, Any]) -> str | None:
    """Prefer installed distribution metadata, then fall back to module __version__."""
    for key in ("metadata_version", "module_version"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def normalize_runtime_version(version: str | None) -> str | None:
    if not isinstance(version, str):
        return None
    value = version.strip()
    if not value:
        return None
    if value[0] in ("v", "V"):
        value = value[1:]
    return value


def runtime_version_status(version: str | None) -> str:
    """Return exact / variant / rejected for a runtime vllm-omni version string."""
    value = normalize_runtime_version(version)
    if value is None:
        return "rejected"
    if value == RUNTIME_VERSION_BASE:
        return "exact"
    if any(pattern.match(value) for pattern in _VARIANT_PATTERNS):
        return "variant"
    return "rejected"


def runtime_version_accepted(version_or_status: str | None) -> bool:
    status = (
        version_or_status if version_or_status in {"exact", "variant"} else runtime_version_status(version_or_status)
    )
    return status in {"exact", "variant"}


def runtime_version_warning(version: str | None) -> str | None:
    if runtime_version_status(version) != "variant":
        return None
    return f"WARNING: runtime vllm-omni version {version!r} is an accepted {RUNTIME_VERSION_BASE} variant, not exact {RUNTIME_VERSION_BASE}"


def decide_setup_action(probe: Mapping[str, Any]) -> dict[str, Any]:
    """Decide whether setup_env.sh should install vllm-omni into the image."""
    if probe.get("probe_failed"):
        return {
            "action": "error",
            "install": False,
            "exit_code": EXIT_ERROR,
            "version": None,
            "file": None,
            "version_status": "rejected",
            "warning": None,
            "reason": f"runtime vllm-omni probe failed: {probe.get('error') or 'unknown error'}",
        }
    importable = bool(probe.get("importable"))
    version = probe.get("version")
    file_value = probe.get("file")
    if not importable:
        return {
            "action": "install",
            "install": True,
            "exit_code": EXIT_INSTALL,
            "version": None,
            "file": None,
            "version_status": "unimportable",
            "warning": None,
            "reason": f"runtime vllm-omni is not importable ({probe.get('error') or 'import failed'})",
        }
    status = runtime_version_status(version)
    if not runtime_version_accepted(status):
        return {
            "action": "error",
            "install": False,
            "exit_code": EXIT_ERROR,
            "version": version,
            "file": file_value,
            "version_status": status,
            "warning": None,
            "reason": (
                f"runtime vllm-omni is importable but version {version!r} is not accepted "
                f"(expected {RUNTIME_VERSION_BASE}, {RUNTIME_VERSION_BASE}+..., or {RUNTIME_VERSION_BASE}.postN); "
                "refusing to replace the image install automatically"
            ),
        }
    kind = "exact" if status == "exact" else "accepted variant"
    return {
        "action": "skip",
        "install": False,
        "exit_code": EXIT_SKIP,
        "version": version,
        "file": file_value,
        "version_status": status,
        "warning": runtime_version_warning(version),
        "reason": f"runtime vllm-omni {version} ({kind}) is already importable; no install needed",
    }


def probe_runtime_vllm_omni(python_bin: str, cwd: str | Path = "/tmp") -> dict[str, Any]:
    """Run the package probe from *cwd* (outside the script checkout) and parse JSON."""
    try:
        completed = subprocess.run(
            [python_bin, "-c", _PROBE_SCRIPT],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
    except OSError as exc:
        return {
            "importable": False,
            "version": None,
            "metadata_version": None,
            "module_version": None,
            "file": None,
            "error": f"{type(exc).__name__}: {exc}",
            "probe_failed": True,
        }
    output = completed.stdout.strip()
    try:
        loaded = json.loads(output)
    except json.JSONDecodeError:
        loaded = None
    if completed.returncode != 0 or not isinstance(loaded, dict):
        detail = (completed.stderr or output or f"exit code {completed.returncode}").strip()
        return {
            "importable": False,
            "version": None,
            "metadata_version": None,
            "module_version": None,
            "file": None,
            "error": f"probe command failed (rc={completed.returncode}): {detail[:300]}",
            "probe_failed": True,
        }
    loaded["version"] = select_runtime_version(loaded)
    return loaded


def write_setup_state(
    path: str | Path,
    installed_by_setup: bool,
    *,
    runtime_version: str | None = None,
    version_status: str | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "installed_by_setup": bool(installed_by_setup),
        "runtime_version": runtime_version,
        "version_status": version_status,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def read_setup_state(path: str | Path) -> bool:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, Mapping):
        return False
    return bool(data.get("installed_by_setup"))


def _print_probe(probe: Mapping[str, Any]) -> None:
    print(f"vllm_omni importable: {'yes' if probe.get('importable') else 'no'}")
    print(f"vllm_omni.__version__: {probe.get('version')}")
    print(f"vllm_omni.__file__: {probe.get('file')}")
    if probe.get("error"):
        print(f"probe detail: {probe.get('error')}")
    warning = runtime_version_warning(probe.get("version"))
    if warning:
        print(warning)


def _probe_importable_status(probe: Mapping[str, Any]) -> str:
    if probe.get("probe_failed") or not probe.get("importable"):
        return "unimportable"
    return runtime_version_status(probe.get("version"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "probe", "post-install", "state"])
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--probe-cwd", default="/tmp")
    parser.add_argument("--state-file", default=None)
    parser.add_argument("--installed", choices=("true", "false"), default=None)
    parser.add_argument("--runtime-version", default=None)
    parser.add_argument("--version-status", default=None)
    args = parser.parse_args(argv)
    if args.command == "state":
        if not args.state_file or args.installed is None:
            parser.error("state requires --state-file and --installed true|false")
        write_setup_state(
            args.state_file,
            args.installed == "true",
            runtime_version=args.runtime_version,
            version_status=args.version_status,
        )
        return 0
    probe = probe_runtime_vllm_omni(args.python_bin, cwd=args.probe_cwd)
    _print_probe(probe)
    if args.command == "probe":
        if probe.get("probe_failed") or not probe.get("importable"):
            return 1
        return 0 if runtime_version_accepted(probe.get("version")) else 1
    if args.command == "post-install":
        status = _probe_importable_status(probe)
        ok = status in {"exact", "variant"}
        if args.state_file:
            write_setup_state(
                args.state_file,
                ok,
                runtime_version=probe.get("version"),
                version_status=status,
            )
        if not ok:
            print(
                f"ERROR: post-install runtime vllm-omni probe failed "
                f"(version={probe.get('version')!r}, status={status})",
                file=sys.stderr,
            )
            return 1
        print(f"Post-install runtime vllm-omni check passed ({status})")
        return 0
    decision = decide_setup_action(probe)
    print(f"setup action: {decision['action']} ({decision['reason']})")
    if args.state_file:
        write_setup_state(
            args.state_file,
            False,
            runtime_version=probe.get("version"),
            version_status=decision.get("version_status"),
        )
    return int(decision["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
