#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

# Compatibility wrapper for the original RaFe v2 staged pipeline. The strict
# Retrieve-Uni GRPO path is run through run_environment_grpo instead.
exec bash scripts/run_multistage_training.sh "$@"
