# Runnable scripts

From the repository root:

```bash
bash retrieve_uni/scripts/run_smoke.sh
```

This runs the complete `q -> r -> D(r) -> d -> y -> R -> GRPO` path with a deterministic toy corpus and writes
`retrieve_uni_runs/toy/summary.json`.

For a real model run:

```bash
bash retrieve_uni/scripts/setup_gpu_env.sh
CONFIG=retrieve_uni/configs/retrieve_uni_gpu.yaml \
  bash retrieve_uni/scripts/run_grpo_gpu.sh
```

`run_grpo_gpu.sh` validates the config and documents the required model adapters. The strict Python API refuses to
silently run without both optimizer callbacks. This is intentional: a rollout-only run is not a Retrieve-Uni training
run. `run_legacy_stages.sh` is only a compatibility wrapper for the original RaFe v2 KTO/pairwise pipeline.

## SSH GPU workflow

Configure an SSH alias and paths in `retrieve_uni/.env` or the shell environment:

```bash
cp retrieve_uni/.env.example retrieve_uni/.env
GPU_HOST=gpu GPU_WORKDIR=~/retrieve_uni bash retrieve_uni/scripts/sync_to_gpu.sh
ENV_FILE=retrieve_uni/.env bash retrieve_uni/scripts/sync_env_to_gpu.sh
ssh gpu 'cd ~/retrieve_uni && bash retrieve_uni/scripts/setup_gpu_env.sh'
ssh gpu 'cd ~/retrieve_uni && bash retrieve_uni/scripts/doctor_gpu.sh'
GPU_HOST=gpu bash retrieve_uni/scripts/run_remote_smoke.sh
GPU_HOST=gpu bash retrieve_uni/scripts/run_remote_gpu.sh --max-queries 32 --steps 1
bash retrieve_uni/scripts/pull_runs_from_gpu.sh
```

`run_grpo_gpu.sh` is currently a single-process strict GRPO runner. The original root scripts remain available through
`run_legacy_stages.sh` for the previously used multi-GPU KTO/pairwise training workflow.
