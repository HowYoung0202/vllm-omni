#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Container side: verify inputs and write results/<machine>/environment.json.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAMPAIGN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${CAMPAIGN_DIR}/../../.." && pwd)}"
MACHINE="${MACHINE:-a3}"
PYTHON_BIN="${PYTHON_BIN:-python}"

export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
set +e
"${PYTHON_BIN}" -m lib.environment \
  --campaign "${CAMPAIGN_DIR}/campaign.json" \
  --repo-dir "${REPO_DIR}" \
  --machine "${MACHINE}" "$@"
ENV_RC=$?
set -e
if [[ "${ENV_RC}" -ne 0 ]]; then
  exit "${ENV_RC}"
fi

DIGEST_OK=0
if "${PYTHON_BIN}" - "${CAMPAIGN_DIR}/campaign.json" "${CAMPAIGN_DIR}" "${MACHINE}" <<'PY'
import json
import sys
from pathlib import Path

campaign = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
env_path = Path(sys.argv[2]) / campaign["results_dir"] / sys.argv[3] / "environment.json"
try:
    environment = json.loads(env_path.read_text(encoding="utf-8"))
except Exception:
    sys.exit(0)
image = environment.get("image") if isinstance(environment, dict) else {}
digest = (image.get("digest") if isinstance(image, dict) else None) or (
    environment.get("image_digest") if isinstance(environment, dict) else None
)
sys.exit(0 if digest else 1)
PY
then
  DIGEST_OK=1
fi
if [[ "${DIGEST_OK}" -ne 1 ]]; then
  echo "!!!!!!!!!!!!!!!! WARNING !!!!!!!!!!!!!!!!" >&2
  echo "Image digest was not collected: env IMAGE_REPO_DIGEST/IMAGE_DIGEST, /var/tmp/vllm-omni-image-metadata.json, and registry lookup were all absent or failed; recipe digest will be 'not collected'." >&2
  echo "When using your own container command, set IMAGE_REPO_DIGEST:" >&2
  echo "  export IMAGE_REPO_DIGEST=\"\$(docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 --format '{{index .RepoDigests 0}}')\"" >&2
  echo "or write {\"repo_digests\": [\"<repo-digest>\"]} to /var/tmp/vllm-omni-image-metadata.json before collect_env.sh." >&2
  echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
fi
