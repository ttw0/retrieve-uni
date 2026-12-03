#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
CONFIG="${CONFIG:-${ROOT_DIR}/retrieve_uni/configs/retrieve_uni_gpu.yaml}"

cd "${ROOT_DIR}"
"${PYTHON}" -m retrieve_uni.cli validate-config --config "${CONFIG}"
exec "${PYTHON}" -m retrieve_uni.run_gpu --config "${CONFIG}" "$@"
