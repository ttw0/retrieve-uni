# Qwen3-8B Reranker Prompt

`system.txt` is read by `QwenCausalRerankerPolicy` before each scoring call.
Edit it while a run is active; the next rollout observes the new content by
checking the file modification time. The prompt is deliberately outside the
versioned default prompt file so experiments can tune it without changing the
legacy fallback.
