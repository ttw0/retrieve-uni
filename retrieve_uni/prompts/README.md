# Prompt resources

这些文件是 Retrieve-Uni strict pipeline 的显式 prompt 资源，按用途固定版本，不再依赖根目录 `src/` 中的隐式常量。

| File | Consumer | Purpose |
|---|---|---|
| `rewriter_system_default.txt` | autoregressive rewriter | 默认中文 query rewriting |
| `rewriter_system_paper_appendix.txt` | autoregressive rewriter | 论文附录 A.3.1 原始模板 |
| `rewriter_system_english_corpus.txt` | autoregressive rewriter | 中文问题到中英混合英文语料检索 |
| `rewriter_system_english_translate.txt` | autoregressive rewriter | 单英文 query rewriting |
| `reader_system_zh.txt` / `reader_system_en.txt` | fixed reader | 有证据 answer generation |
| `reader_system_zh_paper.txt` | fixed reader | 论文附录 A.3.2 中文模板 |
| `no_evidence_reader_system.txt` | fixed reader | `P_G(y*|q,c)` baseline |
| `no_evidence_reader_system_zh.txt` | fixed reader | 中文 `P_G(y*|q,c)` baseline |
| `reranker_system.txt` | Qwen causal-LM listwise reranker | 中文 prefix-conditioned ranking instruction；每一步只允许输出候选文档 ID |
| `qwen3_8b_reranker_prompts/system.txt` | Qwen3-8B causal-LM reranker | 可实时编辑的排序 prompt；按 mtime 自动重载 |
| `evaluator_system.txt` | optional judge | answer equivalence diagnostics |
| `evaluator_zh_paper.txt` | optional judge | 论文附录 A.3.3 原始模板 |
| `rewrite_faithfulness_system.txt` | optional judge | rewrite semantic faithfulness |
| `candidate_mining_faithful_system.txt` | optional candidate mining | faithful rewrite variants |
| `direct_answer_zh.txt` / `direct_answer_en.txt` | baseline | no-retrieval answer baseline |

Prompt 文件的 SHA256、profile 名称和使用方式应写入每次 run 的 manifest；不要在实验中静默修改 prompt。
