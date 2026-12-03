#!/usr/bin/env bash
set -euo pipefail

GPU_HOST="${GPU_HOST:-gpu}"
GPU_WORKDIR="${GPU_WORKDIR:-~/retrieve_uni}"
ENV_FILE="${ENV_FILE:-retrieve_uni/.env}"
if [[ "${1:-}" == "--dry-run" ]]; then
  echo "Would copy ${ENV_FILE} to ${GPU_HOST}:${GPU_WORKDIR}/.env"
  exit 0
fi
[[ -f "${ENV_FILE}" ]] || { echo "Missing ${ENV_FILE}; copy retrieve_uni/.env.example first." >&2; exit 1; }
ssh "${GPU_HOST}" "mkdir -p ${GPU_WORKDIR}"
scp "${ENV_FILE}" "${GPU_HOST}:${GPU_WORKDIR}/.env"
ssh "${GPU_HOST}" "chmod 600 ${GPU_WORKDIR}/.env"
echo "Synced ${ENV_FILE} to ${GPU_HOST}:${GPU_WORKDIR}/.env"
