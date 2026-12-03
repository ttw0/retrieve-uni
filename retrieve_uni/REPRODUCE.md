# Reproduce Retrieve-Uni

This folder is the handoff artifact for reproducing the paper-aligned method.

## 1. Verify the package without GPU

```bash
bash retrieve_uni/scripts/run_smoke.sh
cat retrieve_uni_runs/toy/summary.json
```

The smoke run samples four trajectories per query, computes the no-evidence baseline, candidate pool, prefix-conditioned
ranking, answer-aware reward, relative advantages, joint ratios, and both policy update callbacks.

## 2. Prepare data

Use the root project's WebQA/FreshQA preparation scripts, then point
`retrieve_uni/configs/retrieve_uni_gpu.yaml` (WebQA) or
`retrieve_uni/configs/retrieve_uni_freshqa_zh.yaml` (FreshQA-ZH) at the resulting JSONL files. The required schema is documented in
`retrieve_uni/data/README.md`. Keep train/dev/test disjoint and never use test to choose prompts, checkpoints,
temperature, reward weights, or thresholds.

The standalone adapters can also prepare all paper datasets directly:

```bash
bash retrieve_uni/scripts/prepare_dataset.sh --dataset webqa ...
bash retrieve_uni/scripts/prepare_dataset.sh --dataset freshqa_zh ...
bash retrieve_uni/scripts/prepare_dataset.sh --dataset nq ...
bash retrieve_uni/scripts/prepare_dataset.sh --dataset triviaqa ...
bash retrieve_uni/scripts/prepare_dataset.sh --dataset hotpotqa ...
```

## 3. Select prompts and models

Prompt files under `retrieve_uni/prompts/` are versioned inputs. The rewrite policy should load one of the three
rewriter profiles. The fixed reader must be able to return both an answer and `P_G(y* | q,c,d)`; the no-evidence call
uses an empty document list to obtain `P_G(y* | q,c)`. The reranker must score candidates conditioned on the selected
prefix. The provided GPU template uses `Qwen/Qwen3-8B` as a causal-LM reranker: each candidate document ID is scored
by teacher-forced likelihood under the ranking prompt. This is distinct from the optional BGE sequence-classifier adapter.

## 4. Run on GPU

On the GPU host, install the CUDA-aware environment first:

```bash
bash retrieve_uni/scripts/setup_gpu_env.sh
bash retrieve_uni/scripts/doctor_gpu.sh
```

Construct the adapters described in `retrieve_uni/torch_adapters.py`, a fixed retriever, and a document similarity
function. Then call:

```python
from retrieve_uni import (
    GRPOConfig,
    RetrieveUniEnvironment,
    TransformersRewritePolicy,
    QwenCausalRerankerPolicy,
    TransformersProbabilityReader,
    run_environment_grpo,
)
```

The rewriter and reranker each need an optimizer. Pass their `update_callback(...)` methods to
`run_environment_grpo`. Save the returned stats, prompt hashes, model identifiers, config, and git status under the
run output directory.

The included runner performs those steps directly after the model/data paths in the GPU config are valid:

```bash
bash retrieve_uni/scripts/run_grpo_gpu.sh --max-queries 32 --steps 1
```

Increase `--max-queries` and `--steps` only after the small run completes and its summary/checkpoints are inspected.

For the appendix reference implementation, use the existing staged scripts after preparing
the KTO and pairwise JSONL artifacts:

```bash
bash retrieve_uni/scripts/run_legacy_stages.sh --config configs/models.yaml
```

The appendix hyperparameters are recorded under `training.stage0_sft`, `training.stage1_kto`,
`training.stage2_rewriter`, and `training.stage2_reranker` in each reference YAML. The strict GRPO
runner is the mathematical/full-trajectory variant from the main text; it is not silently substituted
for the appendix's alternating KTO/pairwise losses.

## 5. Expected invariants

The run is valid only when all of these hold:

- each query has exactly `G` complete trajectories;
- every ranking is unique and drawn from `D(r)`;
- reader and retriever parameters are frozen;
- reward includes answer accuracy, likelihood information gain, and redundancy penalty;
- both policies receive the same joint clipped objective and their own reference KL;
- `rho_joint = rho_rewriter * rho_reranker` is recorded;
- dev is used for selection and test is run once after configuration freeze.
