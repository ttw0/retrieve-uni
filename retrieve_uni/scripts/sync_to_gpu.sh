#!/usr/bin/env bash
set -euo pipefail

GPU_HOST="${GPU_HOST:-gpu}"
GPU_WORKDIR="${GPU_WORKDIR:-~/retrieve_uni}"
PACKAGE_NAME="${PACKAGE_NAME:-retrieve_uni}"
LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRY_RUN=""
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN="--dry-run"

if [[ -z "${DRY_RUN}" ]]; then
  ssh "${GPU_HOST}" "mkdir -p ${GPU_WORKDIR}/${PACKAGE_NAME}"
fi
if command -v rsync >/dev/null 2>&1 && ssh "${GPU_HOST}" "command -v rsync >/dev/null 2>&1"; then
  rsync -av ${DRY_RUN} \
    --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude 'runs/' --exclude 'models/' \
    "${LOCAL_DIR}/" "${GPU_HOST}:${GPU_WORKDIR}/${PACKAGE_NAME}/"
else
  if [[ -n "${DRY_RUN}" ]]; then
    echo "[dry-run] rsync unavailable; would archive ${LOCAL_DIR} to ${GPU_HOST}:${GPU_WORKDIR}/${PACKAGE_NAME}"
  else
    tar -czf - -C "$(dirname "${LOCAL_DIR}")" "$(basename "${LOCAL_DIR}")" \
      | ssh "${GPU_HOST}" "tar -xzf - -C ${GPU_WORKDIR}"
  fi
fi
[[ -z "${DRY_RUN}" ]] && echo "Synced ${LOCAL_DIR} to ${GPU_HOST}:${GPU_WORKDIR}/${PACKAGE_NAME}"
