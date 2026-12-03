#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Container side: record the machine fingerprint used by the report.
#   cd /data/vllm-omni && bash "tests/qwen2.1 temp/scripts/collect_env.sh"
set -uo pipefail

REPO_DIR="${REPO_DIR:-/data/vllm-omni}"
MACHINE="${MACHINE:-$(hostname | tr 'A-Z' 'a-z')}"
OUT="tests/qwen2.1 temp/results/${MACHINE}"
mkdir -p "${OUT}"

REPO_DIR="${REPO_DIR}" MACHINE="${MACHINE}" python - <<'EOF'
import json, os, subprocess
from datetime import datetime, timezone
from pathlib import Path

repo = Path(os.environ["REPO_DIR"])
out = Path("tests/qwen2.1 temp/results") / os.environ["MACHINE"]


def sh(cmd, cwd=None):
    try:
        return subprocess.check_output(cmd, shell=True, cwd=cwd, text=True,
                                       stderr=subprocess.DEVNULL).strip() or None
    except Exception:
        return None


def read(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip() or None
    except Exception:
        return None


def pip_versions():
    try:
        frozen = subprocess.check_output(["pip", "freeze"], text=True,
                                         stderr=subprocess.DEVNULL)
    except Exception:
        return {}
    keep = ("vllm", "torch", "triton", "cann", "numpy", "pillow", "pandas", "psutil")
    found = {}
    for line in frozen.splitlines():
        name = line.split("==", 1)[0].strip().lower()
        if name.startswith(keep):
            found[name] = line.split("==", 1)[1].strip() if "==" in line else "?"
    return found


env = {
    "machine": os.environ["MACHINE"],
    "image": os.environ.get("IMAGE"),
    "collected_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "hostname": sh("hostname"),
    "vllm_omni_commit": sh("git rev-parse HEAD", cwd=repo),
    "vllm_omni_tag": sh("git describe --tags --exact-match HEAD", cwd=repo) or "untagged",
    "driver_version": read("/usr/local/Ascend/driver/version.info"),
    "cann_version": sh("cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg 2>/dev/null | head -1"),
    "torch_npu": sh("python -c 'import torch_npu; print(torch_npu.__version__)'"),
    "torch": sh("python -c 'import torch; print(torch.__version__)'"),
    "pip_versions": pip_versions(),
}
out.mkdir(parents=True, exist_ok=True)
(out / "environment.json").write_text(json.dumps(env, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
print(f"wrote {out / 'environment.json'}")
print(json.dumps(env, indent=2, ensure_ascii=False))
EOF

npu-smi info > "${OUT}/npu_smi_before.txt" 2>&1 || true
echo "Also wrote ${OUT}/npu_smi_before.txt"
