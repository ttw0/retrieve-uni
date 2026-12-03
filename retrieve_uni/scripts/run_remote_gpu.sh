#!/usr/bin/env bash
set -euo pipefail

GPU_HOST="${GPU_HOST:-gpu}"
GPU_WORKDIR="${GPU_WORKDIR:-~/retrieve_uni}"
PYTHON="${PYTHON:-/root/miniconda3/envs/retrieve-uni/bin/python}"
CONFIG="${CONFIG:-retrieve_uni/configs/retrieve_uni_gpu.yaml}"
ssh "${GPU_HOST}" "cd ${GPU_WORKDIR} && PYTHON=${PYTHON} bash retrieve_uni/scripts/run_grpo_gpu.sh --config ${CONFIG} ${*:-}"
