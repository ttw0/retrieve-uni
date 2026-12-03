# Configs

`retrieve_uni_toy.yaml` 是无模型依赖的完整 smoke 配置；`retrieve_uni_gpu.yaml` 是 WebQA 主文 GRPO
参考配置；`retrieve_uni_freshqa_zh.yaml` 是 FreshQA-ZH 的跨语言 RRF 配置。

GPU 配置需要替换：

- `retrieval.dataset_file` 和 `retrieval.corpus_file`
- rewriter/reranker/reader 模型与 checkpoint
- `run.output_dir`

当前 GPU 模板使用 `Qwen/Qwen3-8B-Base` 作为 causal-LM reranker，并用文档 ID 的 teacher-forced likelihood
构造 prefix-conditioned ranking policy。若改回 BGE cross-encoder，需要把
`models.reranker_architecture` 改成 `sequence_classifier`，并设置对应的 `reranker_model` 与 reference checkpoint。
Qwen3 reranker 的可调 prompt 位于 `prompts/qwen3_8b_reranker_prompts/system.txt`；配置默认开启
`live_prompt_reload`，训练过程中修改该文件会在下一次评分时生效。

论文最终设置使用 `group_size >= 4`、`clip_epsilon=0.2`、`kl_beta=0.03`、`accuracy/information_gain=0.6/0.4`。
附录的 KTO/pairwise 训练批量、学习率、margin、weight decay 和 warmup 参数均记录在
每份 YAML 的 `training.*` 段；根目录旧版脚本仍是兼容入口，不会自动把历史 BGE cross-encoder
转换成 Qwen causal-LM。
