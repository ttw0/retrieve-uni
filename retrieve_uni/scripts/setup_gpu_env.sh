#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-retrieve-uni}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
INSTALL_MODE="${INSTALL_MODE:-full}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install Miniconda/Anaconda on the GPU machine first." >&2
  exit 1
fi
if ! conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV}"; then
  conda create -y -n "${CONDA_ENV}" "python=${PYTHON_VERSION}"
fi
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"
python -m pip install --upgrade pip -i "${PIP_INDEX_URL}"

case "${INSTALL_MODE}" in
  minimal)
    python -m pip install -r retrieve_uni/requirements.txt -i "${PIP_INDEX_URL}"
    ;;
  torch)
    python -m pip install torch --index-url "${PYTORCH_INDEX_URL}"
    ;;
  full)
    python -m pip install torch --index-url "${PYTORCH_INDEX_URL}"
    python -m pip install -r retrieve_uni/requirements-gpu.txt -i "${PIP_INDEX_URL}"
    ;;
  *)
    echo "Unknown INSTALL_MODE=${INSTALL_MODE}; use minimal, torch, or full." >&2
    exit 2
    ;;
esac

echo "GPU environment ready: conda activate ${CONDA_ENV}"
