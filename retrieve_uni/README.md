# Retrieve-Uni code bundle

这个文件夹是当前工程按论文 **Retrieve-Uni: Jointly Optimizing Query
Rewriting and Reranking for RAG** 整理出的统一视图。原有 `src/`、`scripts/`
和实验产物保持不变；这里提供稳定的论文概念入口、数据契约和代码映射，避免复制一套会逐渐漂移的实现。

## 论文到代码

```text
q,c
  -> rewrite policy pi_theta1       src/rewriter + src/training/sft_lora.py/kto_lora.py
  -> fixed retriever T              src/retriever + src/training/rag_rollout.py
  -> candidate pool D(r)            src/training/rag_rollout.py
  -> reranking policy pi_theta2    src/reranker + src/training/reranker_ce.py
  -> fixed answer generator G       src/evaluation/answer_reader.py
  -> R = accuracy + information gain - redundancy
                                      retrieve_uni/reward.py
  -> group advantage / joint update  retrieve_uni/grpo.py
```

完整文件清单见 [`manifest.yaml`](manifest.yaml)。WebQA 和 FreshQA-ZH 的论文附录参考配置分别是
[`configs/retrieve_uni_gpu.yaml`](configs/retrieve_uni_gpu.yaml) 和
[`configs/retrieve_uni_freshqa_zh.yaml`](configs/retrieve_uni_freshqa_zh.yaml)。
交接和复现实验步骤见 [`REPRODUCE.md`](REPRODUCE.md)，显式 prompt 见 [`prompts/README.md`](prompts/README.md)。
WebQA、FreshQA-ZH、NQ、TriviaQA 和 HotpotQA 的统一数据适配见 [`datasets/README.md`](datasets/README.md)。

## 入口

从仓库根目录执行：

```bash
python -m retrieve_uni map
```

不安装 GPU 依赖即可验证完整 strict 闭环：

```bash
bash retrieve_uni/scripts/run_smoke.sh
```

Python 代码可通过 `retrieve_uni.pipeline` 调用现有 rollout 和 Stage 2 训练：

```python
from retrieve_uni.pipeline import run_joint, run_rollout
```

论文对齐的完整 GRPO 闭环可通过 `run_environment_grpo` 接入 GPU 模型适配器：

```python
from retrieve_uni.pipeline import run_environment_grpo

stats = run_environment_grpo(
    requests,  # (query, context, gold_answer)
    environment=retrieve_uni_environment,
    current_log_prob=evaluate_current_policies,
    update_rewriter=rewriter_optimizer_step,
    update_reranker=reranker_optimizer_step,
)
```

这个严格入口会拒绝缺少任一 policy update callback 的调用；`run_grpo` 仅用于已有 trajectory 的诊断或离线数学验证。

`retrieve_uni.joint_grpo.JointGRPOTrainer` 负责共享 reward、组内 advantage、两套 policy 的联合 ratio、
clipping 和 reference-policy KL；optimizer callback 会同时收到 `rho_rewriter`、`rho_reranker` 与
`rho_joint = rho_rewriter * rho_reranker`，确保两个 policy 对同一联合 objective 求更新。
`retrieve_uni.listwise.ListwiseRankingPolicy` 提供候选文档的
Plackett-Luce 无放回采样和 ranking log-prob。GPU 环境可直接使用
`retrieve_uni.torch_adapters.TransformersRewritePolicy` 和
`QwenCausalRerankerPolicy`，它们分别计算 autoregressive rewrite log-prob 与 Qwen causal-LM 的
prefix-conditioned document-ID likelihood，并提供 GRPO optimizer callback。`TorchConditionalRerankerPolicy`
仍可作为 BGE sequence-classifier fallback。

`retrieve_uni.trajectory.RetrieveUniTrajectory` 可把现有 JSONL trajectory 转成论文中的
`(q, r, D(r), d, y, R)` 契约；`retrieve_uni.reward.answer_aware_reward` 和
`retrieve_uni.grpo` 是无模型依赖的数学组件，便于单元测试和后续替换训练后端。

## 论文附录与代码的边界

论文正文用 GRPO 描述统一策略目标，附录给出的可复现实验实现则明确采用
Stage 0 SFT、Stage 1 KTO、Stage 2 rewriter KTO + reranker pairwise logistic，且 Stage 2 交替更新。
两条路径都保留：`run_environment_grpo` 是严格的共享轨迹 GRPO 入口，
`scripts/run_legacy_stages.sh` 是与附录训练数据和损失一致的交替更新入口。
附录中的成对排序损失可直接由 `retrieve_uni.pairwise.pairwise_logistic_loss` 复用。

GPU runner 默认使用 BGE-M3 归一化 dense/FAISS 检索、Qwen3-8B-Base LoRA 重写器和
prefix-conditioned Qwen causal-LM listwise reranker；读者固定为 Qwen3-8B-Instruct，
并将 prompt 哈希和协议写入 `summary.json`。WebQA 使用 Top-20→Top-20→Top-5，FreshQA-ZH
使用中文/英文 Top-100 RRF→统一重排序→Top-5。配置中的
`protocol.appendix_reference_optimizer_mode: alternating` 与 `training.*` 保留附录实际的
KTO/pairwise 参考实现参数；需要运行该路径时使用 `run_legacy_stages.sh`。

## 推荐运行顺序

正式 WebQA/FreshQA 流程仍使用根目录既有脚本，尤其是 `scripts/run_multistage_training.sh` 和
`scripts/run_freshqa_zh_v2.sh`。本目录用于阅读、验证和逐步替换组件；数据切分、dev gate、blind test 和
checkpoint 规则以 `docs/training_runbook.md` 为准。
