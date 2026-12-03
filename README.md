# Retrieve-Uni

Implementation of **Retrieve-Uni: Jointly Optimizing Query Rewriting and Reranking for RAG**.

## Overview

```text
q, c
  -> rewrite policy pi_theta1       retrieve_uni/torch_adapters.py (TransformersRewritePolicy)
  -> fixed retriever T              retrieve_uni/retrieval.py
  -> candidate pool D(r)            retrieve_uni/environment.py
  -> reranking policy pi_theta2     retrieve_uni/torch_adapters.py (QwenCausalRerankerPolicy)
  -> fixed answer generator G       retrieve_uni/torch_adapters.py (TransformersProbabilityReader)
  -> R = accuracy + info gain - redundancy
                                    retrieve_uni/reward.py
  -> group advantage / joint update retrieve_uni/grpo.py & retrieve_uni/joint_grpo.py
```

Key documentation inside the package:

- Detailed package overview: [`retrieve_uni/README.md`](retrieve_uni/README.md)
- Reproduction guide: [`retrieve_uni/REPRODUCE.md`](retrieve_uni/REPRODUCE.md)
- Dataset adapters (WebQA, FreshQA-ZH, NQ, TriviaQA, HotpotQA): [`retrieve_uni/datasets/README.md`](retrieve_uni/datasets/README.md)
- Versioned prompt assets: [`retrieve_uni/prompts/README.md`](retrieve_uni/prompts/README.md)
- Reference YAML configs: [`retrieve_uni/configs/README.md`](retrieve_uni/configs/README.md)
- Runnable scripts: [`retrieve_uni/scripts/README.md`](retrieve_uni/scripts/README.md)

## Quick Start (CPU Smoke & Unit Tests)

Install minimal dependencies (or use Python 3.10+):

```bash
pip install -r requirements.txt
```

Run the end-to-end deterministic smoke test (no GPU required):

```bash
bash retrieve_uni/scripts/run_smoke.sh
cat retrieve_uni_runs/toy/summary.json
```

Run unit tests:

```bash
pytest
```

Inspect the paper-to-code mapping:

```bash
python -m retrieve_uni map
```

## GPU Training

Install GPU dependencies and validate the environment:

```bash
bash retrieve_uni/scripts/setup_gpu_env.sh
bash retrieve_uni/scripts/doctor_gpu.sh
```

Prepare datasets and run strict GRPO training:

```bash
bash retrieve_uni/scripts/prepare_dataset.sh --dataset webqa --help
bash retrieve_uni/scripts/run_grpo_gpu.sh --max-queries 32 --steps 1
```

Copy and configure environment variables if needed:

```bash
cp retrieve_uni/.env.example retrieve_uni/.env
```

> **Note on legacy wrappers**: `retrieve_uni/scripts/run_legacy_stages.sh`, `retrieve_uni/scripts/evaluate_legacy.sh`, and the legacy adapters `run_rollout` / `run_joint` in `retrieve_uni/pipeline.py` are compatibility wrappers for an earlier multi-stage KTO/pairwise codebase and are not part of the standalone strict GRPO pipeline.
