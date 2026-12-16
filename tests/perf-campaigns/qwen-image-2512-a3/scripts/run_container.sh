#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Host side: start the A3 vLLM-Omni v0.34.0 container.
# Usage: bash run_container.sh [container-name]
#        CONTAINER=my-a3-name bash run_container.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLUG="$(basename "$(cd "${SCRIPT_DIR}/.." && pwd)")"
CONTAINER="${CONTAINER:-${SLUG}-perf}"
if [[ $# -gt 0 ]]; then
  CONTAINER="$1"
fi
IMAGE="quay.io/ascend/vllm-omni:v0.34.0-a3"

if ! command -v docker >/dev/null 2>&1; then
  echo "docker is not available on PATH" >&2
  exit 1
fi

if docker ps -a --format '{{.Names}}' | grep -Fxq "${CONTAINER}"; then
  echo "container '${CONTAINER}' already exists; refusing to remove or reuse it. Remove/rename it yourself." >&2
  exit 1
fi

# Optional host bind mount: when REPO_DIR is set, mount the same path
# read-write inside the container; otherwise keep the exact owner command.
REPO_MOUNT_ARGS=()
if [[ -n "${REPO_DIR:-}" ]]; then
  REPO_MOUNT_ARGS+=(-v "${REPO_DIR}:${REPO_DIR}")
fi

docker run --init --name "${CONTAINER}" \
    --privileged --shm-size=64g --entrypoint /bin/bash \
    --add-host=host.docker.internal:host-gateway \
    --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
    --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
    --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
    --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
    --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -p 8091:8091 \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
    "${REPO_MOUNT_ARGS[@]}" \
    -v /mnt/sfs_turbo/ascend-ci-share-nv-action-vllm-benchmarks/:/root/.cache/  \
    -e HF_ENDPOINT=https://hf-mirror.com \
    -d quay.io/ascend/vllm-omni:v0.34.0-a3 -c 'tail -f /dev/null' || {
  echo "docker run failed" >&2
  exit 1
}

# Record image metadata inside the container so collect_env.sh can report the
# pullable RepoDigests digest even though the container has no docker socket.
IMAGE_META="$(docker image inspect "${IMAGE}" --format '{"id": {{json .Id}}, "repo_tags": {{json .RepoTags}}, "repo_digests": {{json .RepoDigests}}}' 2>/dev/null || true)"
if [[ -n "${IMAGE_META}" ]]; then
  printf '%s\n' "${IMAGE_META}" | docker exec -i "${CONTAINER}" bash -c 'cat > /var/tmp/vllm-omni-image-metadata.json' || true
fi

cat <<EOF

Container '${CONTAINER}' is running (${IMAGE}).

Enter the container:
  docker exec -it ${CONTAINER} bash

Put this branch checkout inside the container (at any path), then run:
  cd <checkout-path>
  bash tests/perf-campaigns/${SLUG}/scripts/run_all.sh
EOF
