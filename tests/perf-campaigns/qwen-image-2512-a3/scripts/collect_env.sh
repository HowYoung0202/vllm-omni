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
exec "${PYTHON_BIN}" -m lib.environment \
  --campaign "${CAMPAIGN_DIR}/campaign.json" \
  --repo-dir "${REPO_DIR}" \
  --machine "${MACHINE}" "$@"
