#!/usr/bin/env bash
set -euo pipefail

GPU_HOST="${GPU_HOST:-gpu}"
GPU_WORKDIR="${GPU_WORKDIR:-~/retrieve_uni}"
PYTHON="${PYTHON:-python3}"
ssh "${GPU_HOST}" "cd ${GPU_WORKDIR} && PYTHON=${PYTHON} bash retrieve_uni/scripts/run_smoke.sh"
