#!/usr/bin/env bash
set -euo pipefail

GPU_HOST="${GPU_HOST:-gpu}"
GPU_WORKDIR="${GPU_WORKDIR:-~/retrieve_uni}"
LOCAL_OUTPUT="${LOCAL_OUTPUT:-retrieve_uni_runs/from_gpu}"
mkdir -p "${LOCAL_OUTPUT}"
rsync -av "${GPU_HOST}:${GPU_WORKDIR}/runs/" "${LOCAL_OUTPUT}/runs/"
rsync -av "${GPU_HOST}:${GPU_WORKDIR}/retrieve_uni_runs/" "${LOCAL_OUTPUT}/retrieve_uni_runs/" || true
echo "Pulled runs from ${GPU_HOST}:${GPU_WORKDIR} to ${LOCAL_OUTPUT}"
