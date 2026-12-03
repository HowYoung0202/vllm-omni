#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Host side: launch the vLLM-Ascend v0.34.0 container on an A2 or A3 machine.
#
# Usage (on the remote machine):
#   MACHINE=a2 bash "tests/qwen2.1 temp/scripts/run_container.sh"
#   MACHINE=a3 CARDS=8   bash "tests/qwen2.1 temp/scripts/run_container.sh"
#
# Mounts:
#   /data/vllm-omni   vLLM-Omni source tree (tag v0.34.0) + this campaign dir
#   /data/models      Qwen-Image-2.1 and Qwen-Image-2.1-Turbo checkpoints
set -euo pipefail

MACHINE="${MACHINE:-a2}"
CARDS="${CARDS:-8}"
REPO_DIR="${REPO_DIR:-/data/vllm-omni}"

case "${MACHINE}" in
  a2) IMAGE="quay.io/atlas-ci/vllm-ascend:v0.34.0" ;;
  a3) IMAGE="quay.io/atlas-ci/vllm-ascend:v0.34.0-a3" ;;
  *)  echo "MACHINE must be 'a2' or 'a3' (got '${MACHINE}')" >&2; exit 1 ;;
esac

CONTAINER="qwen21-perf-${MACHINE}"
DEVICE_ARGS=()
for i in $(seq 0 $((CARDS - 1))); do
  DEVICE_ARGS+=(--device "/dev/davinci${i}")
done

docker rm -f "${CONTAINER}" >/dev/null 2>&1 || true
docker pull "${IMAGE}"

docker run -d \
  --name "${CONTAINER}" \
  --init \
  --restart unless-stopped \
  --shm-size=64g \
  "${DEVICE_ARGS[@]}" \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /data:/data \
  -p 8091:8091 \
  -e MACHINE="${MACHINE}" \
  -e IMAGE="${IMAGE}" \
  "${IMAGE}" sleep infinity

cat <<EOF

Container '${CONTAINER}' is running (${IMAGE}, ${CARDS} cards).
Enter and run the campaign:

  docker exec -it ${CONTAINER} bash
  cd ${REPO_DIR}
  bash "tests/qwen2.1 temp/scripts/setup_env.sh"
  bash "tests/qwen2.1 temp/scripts/collect_env.sh"
  # single card, both models:
  bash "tests/qwen2.1 temp/scripts/run_campaign.sh"
  # 4-card Ulysses:
  PARALLELISM=sp4 DEVICES=0,1,2,3 bash "tests/qwen2.1 temp/scripts/run_campaign.sh"
EOF
