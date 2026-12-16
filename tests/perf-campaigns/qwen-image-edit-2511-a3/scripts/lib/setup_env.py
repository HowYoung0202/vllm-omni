# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Runtime vLLM-Omni probe and setup decision logic for setup_env.sh."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ACCEPTED_RUNTIME_VERSIONS = ("0.34.0", "v0.34.0")
EXIT_SKIP = 0
EXIT_INSTALL = 10
EXIT_ERROR = 1

_PROBE_SCRIPT = r"""
import json

try:
    import vllm_omni

    info = {
        "importable": True,
        "version": getattr(vllm_omni, "__version__", ""),
        "file": getattr(vllm_omni, "__file__", None),
        "error": None,
    }
except Exception as exc:
    info = {
        "importable": False,
        "version": None,
        "file": None,
        "error": f"{type(exc).__name__}: {exc}",
    }
print(json.dumps(info))
"""


def decide_setup_action(probe: Mapping[str, Any]) -> dict[str, Any]:
    """Decide whether setup_env.sh should install vllm-omni into the image."""
    if probe.get("probe_failed"):
        return {
            "action": "error",
            "install": False,
            "exit_code": EXIT_ERROR,
            "version": None,
            "file": None,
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
            "reason": f"runtime vllm-omni is not importable ({probe.get('error') or 'import failed'})",
        }
    if version not in ACCEPTED_RUNTIME_VERSIONS:
        return {
            "action": "error",
            "install": False,
            "exit_code": EXIT_ERROR,
            "version": version,
            "file": file_value,
            "reason": (
                f"runtime vllm-omni is importable but version {version!r} is not in "
                f"{ACCEPTED_RUNTIME_VERSIONS}; refusing to replace the image install automatically"
            ),
        }
    return {
        "action": "skip",
        "install": False,
        "exit_code": EXIT_SKIP,
        "version": version,
        "file": file_value,
        "reason": f"runtime vllm-omni {version} is already importable; no install needed",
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
            "file": None,
            "error": f"probe command failed (rc={completed.returncode}): {detail[:300]}",
            "probe_failed": True,
        }
    return loaded


def write_setup_state(path: str | Path, installed_by_setup: bool) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "installed_by_setup": bool(installed_by_setup),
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "probe", "state"])
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--probe-cwd", default="/tmp")
    parser.add_argument("--state-file", default=None)
    parser.add_argument("--installed", choices=("true", "false"), default=None)
    args = parser.parse_args(argv)
    if args.command == "state":
        if not args.state_file or args.installed is None:
            parser.error("state requires --state-file and --installed true|false")
        write_setup_state(args.state_file, args.installed == "true")
        return 0
    probe = probe_runtime_vllm_omni(args.python_bin, cwd=args.probe_cwd)
    _print_probe(probe)
    if args.command == "probe":
        return 1 if probe.get("probe_failed") else 0
    decision = decide_setup_action(probe)
    print(f"setup action: {decision['action']} ({decision['reason']})")
    if args.state_file:
        write_setup_state(args.state_file, False)
    return int(decision["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
