#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/retrieve_uni_runs/toy}"

cd "${ROOT_DIR}"
"${PYTHON}" -m retrieve_uni.smoke --output-dir "${OUTPUT_DIR}" "$@"
