#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
NPROC="${NPROC:-1}"
"${PYTHON}" - <<'PY'
import importlib
import json
import os
import platform
import sys

report = {
    "python": sys.executable,
    "python_version": platform.python_version(),
    "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES", ""),
}
try:
    import torch
    report.update({
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    })
except Exception as exc:
    report["torch_error"] = f"{type(exc).__name__}: {exc}"
for name in ("transformers", "peft", "sentence_transformers", "datasets", "yaml", "accelerate", "bitsandbytes", "openai", "dotenv"):
    try:
        module = importlib.import_module(name)
        report[f"import_{name}"] = getattr(module, "__version__", "ok")
    except Exception as exc:
        report[f"import_{name}_error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(report, ensure_ascii=False, indent=2))
PY

if [[ "${REQUIRE_GPU:-1}" == "1" ]]; then
  "${PYTHON}" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available")
if torch.cuda.device_count() < 1:
    raise SystemExit("No CUDA devices are visible")
PY
fi
