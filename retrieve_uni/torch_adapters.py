"""Optional Transformers/PEFT adapters for the strict GRPO environment.

Importing this module does not import torch. The dependency is required only
when one of the adapter classes is instantiated on the training machine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .environment import ReaderOutput, RetrievedDocument
from .joint_grpo import GRPOUpdateBatch, JointRollout, PolicyAction
from .listwise import ListwiseRankingPolicy
from .prompts import load_prompt


def _load_runtime() -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Retrieve-Uni Transformers adapters require torch and transformers; "
            "install requirements.txt on the GPU machine."
        ) from exc
    try:
        from peft import PeftConfig, PeftModel
    except ImportError:
        PeftConfig = None
        PeftModel = None
    return torch, (AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer), (PeftConfig, PeftModel)


def _load_causal_model(
    *,
    model_name: str,
    checkpoint: str,
    cache_dir: str | None,
    torch: Any,
    model_cls: Any,
    peft_runtime: tuple[Any, Any],
    load_in_4bit: bool = False,
) -> Any:
    peft_config_cls, peft_model_cls = peft_runtime
    base_path = checkpoint or model_name
    load_kwargs = {
        "cache_dir": cache_dir,
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else None,
    }
    if load_in_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("4-bit loading is only supported on a CUDA training host")
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError("4-bit loading requires transformers BitsAndBytesConfig") from exc
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"
    if peft_config_cls is not None and peft_model_cls is not None and checkpoint:
        try:
            peft_config = peft_config_cls.from_pretrained(checkpoint)
            base_path = peft_config.base_model_name_or_path or model_name
            base_model = model_cls.from_pretrained(
                base_path,
                **load_kwargs,
            )
            return peft_model_cls.from_pretrained(base_model, checkpoint)
        except Exception:
            pass
    return model_cls.from_pretrained(base_path, **load_kwargs)


def _causal_completion_log_prob(
    *,
    model: Any,
    tokenizer: Any,
    prompt: str,
    completion: str,
    device: Any,
    torch: Any,
    max_length: int,
) -> Any:
    """Teacher-forced log P(completion | prompt) for causal-LM ranking."""

    prompt_ids = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )["input_ids"].to(device)
    completion_ids = tokenizer(completion, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    if completion_ids.shape[1] == 0:
        raise ValueError("ranking completion must not be empty")
    full_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    logits = model(input_ids=full_ids).logits[:, :-1, :]
    targets = full_ids[:, 1:]
    token_log_probs = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token_log_probs[:, prompt_ids.shape[1] - 1 :].sum()


def build_reranker_prompt(
    system_prompt: str,
    *,
    query: str,
    rewrites: Sequence[str],
    candidates: Sequence[RetrievedDocument],
    selected: Sequence[str],
) -> str:
    """Render the deterministic prefix-conditioned prompt used for scoring."""

    candidate_text = "\n".join(f"[{document.doc_id}] {document.text}" for document in candidates)
    prefix = ", ".join(str(item) for item in selected) or "<none>"
    rewrite_text = " | ".join(str(item) for item in rewrites) or "<none>"
    return (
        f"{system_prompt.strip()}\n\n"
        f"用户问题：{query}\n"
        f"忠实查询改写：{rewrite_text}\n"
        f"已选择文档前缀：{prefix}\n"
        f"候选文档池（格式：[文档ID] 文档内容）：\n{candidate_text}\n\n"
        "下一文档 ID："
    )


@dataclass
class TransformersRewritePolicy:
    """Autoregressive rewrite policy with current/reference log-probabilities."""

    base_model: str
    checkpoint: str
    reference_checkpoint: str
    cache_dir: str | None = None
    max_new_tokens: int = 96
    temperature: float = 0.7
    rewrite_count: int = 1
    system_prompt: str = ""
    prompt_profile: str = "default"
    prompt_dir: str | None = None
    load_in_4bit: bool = False
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    optimizer: Any = None

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive for trajectory sampling")
        if self.rewrite_count < 1:
            raise ValueError("rewrite_count must be >= 1")
        if not self.system_prompt:
            self.system_prompt = load_prompt(self.prompt_profile, prompt_dir=self.prompt_dir)
        torch, model_classes, peft_runtime = _load_runtime()
        model_cls, _sequence_cls, tokenizer_cls = model_classes
        self._torch = torch
        self._tokenizer = tokenizer_cls.from_pretrained(
            self.checkpoint or self.base_model,
            cache_dir=self.cache_dir,
            trust_remote_code=True,
        )
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = _load_causal_model(
            model_name=self.base_model,
            checkpoint=self.checkpoint,
            cache_dir=self.cache_dir,
            torch=torch,
            model_cls=model_cls,
            peft_runtime=peft_runtime,
            load_in_4bit=self.load_in_4bit,
        )
        if self.use_lora:
            try:
                from peft import LoraConfig, TaskType, get_peft_model
            except ImportError as exc:
                raise RuntimeError("TransformersRewritePolicy with use_lora=True requires peft") from exc
            # A checkpoint that already contains an adapter is loaded above;
            # only attach a fresh adapter when the checkpoint is a base model.
            if not hasattr(self._model, "peft_config"):
                self._model = get_peft_model(
                    self._model,
                    LoraConfig(
                        task_type=TaskType.CAUSAL_LM,
                        r=self.lora_r,
                        lora_alpha=self.lora_alpha,
                        lora_dropout=self.lora_dropout,
                        target_modules=list(self.lora_target_modules),
                        bias="none",
                    ),
                )
        self._reference = _load_causal_model(
            model_name=self.base_model,
            checkpoint=self.reference_checkpoint,
            cache_dir=self.cache_dir,
            torch=torch,
            model_cls=model_cls,
            peft_runtime=peft_runtime,
            load_in_4bit=self.load_in_4bit,
        )
        self._device = next(self._model.parameters()).device
        self._model.train()
        self._reference.eval()
        for parameter in self._reference.parameters():
            parameter.requires_grad_(False)

    def sample(self, query: str, context: Any) -> PolicyAction:
        prompt = self._prompt(query, context)
        rewrites = tuple(self._sample_one(prompt) for _ in range(self.rewrite_count))
        behavior = self.log_prob(query, context, rewrites)
        reference = self.reference_log_prob(query, context, rewrites)
        return PolicyAction(rewrites, behavior, reference)

    def _sample_one(self, prompt: str) -> str:
        encoded = self._tokenizer(prompt, return_tensors="pt").to(self._device)
        with self._torch.no_grad():
            generated = self._model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        continuation = generated[:, encoded["input_ids"].shape[1] :]
        rewrite = self._tokenizer.decode(continuation[0], skip_special_tokens=True).strip()
        if not rewrite:
            raise ValueError("rewriter generated an empty rewrite")
        return rewrite

    def log_prob(self, query: str, context: Any, rewrites: Sequence[str] | str) -> float:
        return float(self._log_prob_tensor(self._model, query, context, rewrites).detach().item())

    def reference_log_prob(self, query: str, context: Any, rewrites: Sequence[str] | str) -> float:
        with self._torch.no_grad():
            return float(self._log_prob_tensor(self._reference, query, context, rewrites).item())

    def update_callback(self, *, clip_epsilon: float = 0.2, kl_beta: float = 0.03) -> Callable[..., Mapping[str, Any]]:
        if self.optimizer is None:
            raise ValueError("TransformersRewritePolicy requires an optimizer for GRPO updates")

        def update(
            rollouts: Sequence[JointRollout],
            objectives: Sequence[float],
            advantages: Sequence[float],
            batch: GRPOUpdateBatch | None = None,
        ) -> Mapping[str, Any]:
            self.optimizer.zero_grad(set_to_none=True)
            losses = []
            for rollout, advantage in zip(rollouts, advantages):
                current = self._log_prob_tensor(
                    self._model,
                    rollout.trajectory.query,
                    rollout.context,
                    rollout.trajectory.rewrites,
                )
                reference = self._log_prob_tensor(
                    self._reference,
                    rollout.trajectory.query,
                    rollout.context,
                    rollout.trajectory.rewrites,
                ).detach()
                old = self._torch.tensor(rollout.rewrite.behavior_log_prob, device=current.device)
                ratio = self._torch.exp(current - old)
                other_ratio = (
                    self._torch.exp(self._torch.tensor(batch.reranker_log_ratios[len(losses)], device=current.device))
                    if batch is not None
                    else self._torch.ones((), device=current.device)
                )
                joint_ratio = ratio * other_ratio
                clipped = self._torch.clamp(joint_ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
                adv = self._torch.tensor(float(advantage), device=current.device)
                surrogate = self._torch.minimum(joint_ratio * adv, clipped * adv)
                log_ratio = reference - current
                kl = self._torch.exp(log_ratio) - log_ratio - 1.0
                losses.append(-surrogate + kl_beta * kl)
            loss = self._torch.stack(losses).mean()
            loss.backward()
            self.optimizer.step()
            return {"loss": float(loss.detach().item()), "rows": len(rollouts)}

        return update

    def _prompt(self, query: str, context: Any) -> str:
        user_content = str(query)
        if self.prompt_profile == "paper_appendix":
            user_content = load_prompt("rewriter_user_paper", prompt_dir=self.prompt_dir).replace(
                "[ORIGINAL QUERY]", str(query)
            )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]
        if hasattr(self._tokenizer, "apply_chat_template"):
            return self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return f"{self.system_prompt}\n{user_content}\n"

    def _log_prob_tensor(self, model: Any, query: str, context: Any, rewrites: Sequence[str] | str) -> Any:
        prompt = self._prompt(query, context)
        completion = rewrites if isinstance(rewrites, str) else "\n".join(str(item) for item in rewrites)
        prompt_ids = self._tokenizer(prompt, return_tensors="pt")["input_ids"].to(self._device)
        completion_ids = self._tokenizer(completion, return_tensors="pt", add_special_tokens=False)["input_ids"].to(
            self._device
        )
        full_ids = self._torch.cat([prompt_ids, completion_ids], dim=1)
        logits = model(input_ids=full_ids).logits[:, :-1, :]
        target = full_ids[:, 1:]
        token_log_probs = self._torch.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        return token_log_probs[:, prompt_ids.shape[1] - 1 :].sum()


@dataclass
class QwenCausalRerankerPolicy:
    """Qwen3-style causal LM used as a prefix-conditioned ranking policy.

    Each candidate receives a teacher-forced likelihood score for its document
    ID under a prompt containing the query, rewrites, candidate pool, and
    already selected prefix. A Plackett-Luce distribution over those scores
    samples the next document without replacement.
    """

    model_name: str
    reference_checkpoint: str = ""
    cache_dir: str | None = None
    temperature: float = 1.0
    max_length: int = 4096
    ranking_system_prompt: str = ""
    prompt_dir: str | None = None
    ranking_prompt_path: str | None = None
    live_prompt_reload: bool = True
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    optimizer: Any = None

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if self.ranking_prompt_path is None and self.prompt_dir:
            nested_prompt = Path(self.prompt_dir) / "qwen3_8b_reranker_prompts" / "system.txt"
            if nested_prompt.exists():
                self.ranking_prompt_path = str(nested_prompt)
        self._ranking_prompt_mtime_ns: int | None = None
        if not self.ranking_system_prompt and not self.ranking_prompt_path:
            self.ranking_system_prompt = load_prompt("reranker", prompt_dir=self.prompt_dir)
        torch, model_classes, peft_runtime = _load_runtime()
        model_cls, _sequence_cls, tokenizer_cls = model_classes
        self._torch = torch
        self._tokenizer = tokenizer_cls.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            trust_remote_code=True,
        )
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = _load_causal_model(
            model_name=self.model_name,
            checkpoint=self.model_name,
            cache_dir=self.cache_dir,
            torch=torch,
            model_cls=model_cls,
            peft_runtime=peft_runtime,
        )
        if self.use_lora:
            try:
                from peft import LoraConfig, TaskType, get_peft_model
            except ImportError as exc:
                raise RuntimeError("QwenCausalRerankerPolicy with use_lora=True requires peft") from exc
            self._model = get_peft_model(
                self._model,
                LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=self.lora_r,
                    lora_alpha=self.lora_alpha,
                    lora_dropout=self.lora_dropout,
                    target_modules=list(self.lora_target_modules),
                    bias="none",
                ),
            )
        self._reference = _load_causal_model(
            model_name=self.model_name,
            checkpoint=self.reference_checkpoint or self.model_name,
            cache_dir=self.cache_dir,
            torch=torch,
            model_cls=model_cls,
            peft_runtime=peft_runtime,
        )
        self._device = next(self._model.parameters()).device
        self._model.train()
        self._reference.eval()
        for parameter in self._reference.parameters():
            parameter.requires_grad_(False)
        self._sampler = ListwiseRankingPolicy(temperature=self.temperature)

    def _current_ranking_system_prompt(self) -> str:
        """Read the optional Qwen prompt when its mtime changes."""

        if not self.ranking_prompt_path:
            return self.ranking_system_prompt
        path = Path(self.ranking_prompt_path)
        stat = path.stat()
        if not self.live_prompt_reload and self._ranking_prompt_mtime_ns is not None:
            return self.ranking_system_prompt
        if self._ranking_prompt_mtime_ns != stat.st_mtime_ns:
            content = path.read_text(encoding="utf-8").strip()
            if not content:
                raise ValueError(f"Qwen reranker prompt is empty: {path}")
            self.ranking_system_prompt = content
            self._ranking_prompt_mtime_ns = stat.st_mtime_ns
        return self.ranking_system_prompt

    def sample(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        *,
        top_k: int,
    ) -> PolicyAction:
        candidate_ids = [document.doc_id for document in candidates]
        return self._sampler.sample_conditional(
            candidate_ids,
            lambda selected: self._score_map(self._model, query, rewrites, candidates, selected),
            lambda selected: self._score_map(self._reference, query, rewrites, candidates, selected),
            top_k=top_k,
        )

    def log_prob(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        ranking: Sequence[str],
    ) -> float:
        return float(self.log_prob_tensor(query, context, rewrites, candidates, ranking, self._model).detach().item())

    def update_callback(self, *, clip_epsilon: float = 0.2, kl_beta: float = 0.03) -> Callable[..., Mapping[str, Any]]:
        if self.optimizer is None:
            raise ValueError("QwenCausalRerankerPolicy requires an optimizer for GRPO updates")

        def update(
            rollouts: Sequence[JointRollout],
            objectives: Sequence[float],
            advantages: Sequence[float],
            batch: GRPOUpdateBatch | None = None,
        ) -> Mapping[str, Any]:
            self.optimizer.zero_grad(set_to_none=True)
            losses = []
            for index, (rollout, advantage) in enumerate(zip(rollouts, advantages)):
                current = self.log_prob_tensor(
                    rollout.trajectory.query,
                    rollout.context,
                    rollout.trajectory.rewrites,
                    rollout.candidates,
                    rollout.trajectory.ranked_doc_ids,
                    self._model,
                )
                with self._torch.no_grad():
                    reference = self.log_prob_tensor(
                        rollout.trajectory.query,
                        rollout.context,
                        rollout.trajectory.rewrites,
                        rollout.candidates,
                        rollout.trajectory.ranked_doc_ids,
                        self._reference,
                    )
                old = self._torch.tensor(rollout.ranking.behavior_log_prob, device=current.device)
                ratio = self._torch.exp(current - old)
                other_ratio = (
                    self._torch.exp(self._torch.tensor(batch.rewriter_log_ratios[index], device=current.device))
                    if batch is not None
                    else self._torch.ones((), device=current.device)
                )
                joint_ratio = ratio * other_ratio
                clipped = self._torch.clamp(joint_ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
                adv = self._torch.tensor(float(advantage), device=current.device)
                surrogate = self._torch.minimum(joint_ratio * adv, clipped * adv)
                log_ratio = reference - current
                kl = self._torch.exp(log_ratio) - log_ratio - 1.0
                losses.append(-surrogate + kl_beta * kl)
            loss = self._torch.stack(losses).mean()
            loss.backward()
            self.optimizer.step()
            return {"loss": float(loss.detach().item()), "rows": len(rollouts)}

        return update

    def _score_map(
        self,
        model: Any,
        query: str,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        selected: Sequence[str],
    ) -> Mapping[str, float]:
        with self._torch.no_grad():
            scores = self._score_tensor(model, query, rewrites, candidates, selected)
        return {document.doc_id: float(value) for document, value in zip(candidates, scores.tolist())}

    def _score_tensor(
        self,
        model: Any,
        query: str,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        selected: Sequence[str],
    ) -> Any:
        scores = []
        system_prompt = self._current_ranking_system_prompt()
        for document in candidates:
            prompt = build_reranker_prompt(
                system_prompt,
                query=query,
                rewrites=rewrites,
                candidates=candidates,
                selected=selected,
            )
            scores.append(
                _causal_completion_log_prob(
                    model=model,
                    tokenizer=self._tokenizer,
                    prompt=prompt,
                    completion=document.doc_id,
                    device=self._device,
                    torch=self._torch,
                    max_length=self.max_length,
                )
            )
        return self._torch.stack(scores)

    def log_prob_tensor(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        ranking: Sequence[str],
        model: Any,
    ) -> Any:
        available = list(candidates)
        selected: list[str] = []
        total = self._torch.zeros((), device=self._device)
        for doc_id in ranking:
            ids = [document.doc_id for document in available]
            if doc_id not in ids:
                raise ValueError("ranking contains a document outside candidates")
            scores = self._score_tensor(model, query, rewrites, available, selected)
            log_probs = self._torch.log_softmax(scores / self.temperature, dim=0)
            total = total + log_probs[ids.index(doc_id)]
            selected.append(doc_id)
            available = [document for document in available if document.doc_id != doc_id]
        return total


@dataclass
class TorchConditionalRerankerPolicy:
    """Torch cross-encoder scorer exposed as a prefix-conditioned policy."""

    model_name: str
    reference_checkpoint: str = ""
    cache_dir: str | None = None
    temperature: float = 1.0
    max_length: int = 512
    ranking_system_prompt: str = ""
    prompt_dir: str | None = None
    optimizer: Any = None

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if not self.ranking_system_prompt:
            self.ranking_system_prompt = load_prompt("reranker", prompt_dir=self.prompt_dir)
        torch, model_classes, _peft_runtime = _load_runtime()
        _causal_cls, sequence_cls, tokenizer_cls = model_classes
        self._torch = torch
        self._tokenizer = tokenizer_cls.from_pretrained(self.reference_checkpoint or self.model_name, cache_dir=self.cache_dir)
        self._model = sequence_cls.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            num_labels=1,
            trust_remote_code=True,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self._reference = sequence_cls.from_pretrained(
            self.reference_checkpoint or self.model_name,
            cache_dir=self.cache_dir,
            num_labels=1,
            trust_remote_code=True,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self._device = next(self._model.parameters()).device
        self._model.train()
        self._reference.eval()
        for parameter in self._reference.parameters():
            parameter.requires_grad_(False)
        self._sampler = ListwiseRankingPolicy(temperature=self.temperature)

    def sample(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        *,
        top_k: int,
    ) -> PolicyAction:
        candidate_ids = [document.doc_id for document in candidates]
        return self._sampler.sample_conditional(
            candidate_ids,
            lambda selected: self._score_map(self._model, query, rewrites, candidates, selected),
            lambda selected: self._score_map(self._reference, query, rewrites, candidates, selected),
            top_k=top_k,
        )

    def log_prob(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        ranking: Sequence[str],
    ) -> float:
        return float(self.log_prob_tensor(query, context, rewrites, candidates, ranking, self._model).detach().item())

    def update_callback(self, *, clip_epsilon: float = 0.2, kl_beta: float = 0.03) -> Callable[..., Mapping[str, Any]]:
        if self.optimizer is None:
            raise ValueError("TorchConditionalRerankerPolicy requires an optimizer for GRPO updates")

        def update(
            rollouts: Sequence[JointRollout],
            objectives: Sequence[float],
            advantages: Sequence[float],
            batch: GRPOUpdateBatch | None = None,
        ) -> Mapping[str, Any]:
            self.optimizer.zero_grad(set_to_none=True)
            losses = []
            for rollout, advantage in zip(rollouts, advantages):
                current = self.log_prob_tensor(
                    rollout.trajectory.query,
                    rollout.context,
                    rollout.trajectory.rewrites,
                    rollout.candidates,
                    rollout.trajectory.ranked_doc_ids,
                    self._model,
                )
                with self._torch.no_grad():
                    reference = self.log_prob_tensor(
                        rollout.trajectory.query,
                        rollout.context,
                        rollout.trajectory.rewrites,
                        rollout.candidates,
                        rollout.trajectory.ranked_doc_ids,
                        self._reference,
                    )
                old = self._torch.tensor(rollout.ranking.behavior_log_prob, device=current.device)
                ratio = self._torch.exp(current - old)
                other_ratio = (
                    self._torch.exp(self._torch.tensor(batch.rewriter_log_ratios[len(losses)], device=current.device))
                    if batch is not None
                    else self._torch.ones((), device=current.device)
                )
                joint_ratio = ratio * other_ratio
                clipped = self._torch.clamp(joint_ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
                adv = self._torch.tensor(float(advantage), device=current.device)
                surrogate = self._torch.minimum(joint_ratio * adv, clipped * adv)
                log_ratio = reference - current
                kl = self._torch.exp(log_ratio) - log_ratio - 1.0
                losses.append(-surrogate + kl_beta * kl)
            loss = self._torch.stack(losses).mean()
            loss.backward()
            self.optimizer.step()
            return {"loss": float(loss.detach().item()), "rows": len(rollouts)}

        return update

    def _score_map(
        self,
        model: Any,
        query: str,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        selected: Sequence[str],
    ) -> Mapping[str, float]:
        with self._torch.no_grad():
            values = self._score_tensor(model, query, rewrites, candidates, selected)
        return {document.doc_id: float(value) for document, value in zip(candidates, values.tolist())}

    def _score_tensor(
        self,
        model: Any,
        query: str,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        selected: Sequence[str],
    ) -> Any:
        prefix = "\n".join(str(item) for item in selected)
        texts = [
            f"{self.ranking_system_prompt}\nQuestion: {query}\nRewrites: {' | '.join(rewrites)}"
            f"\nSelected: {prefix}\nDocument ID: {doc.doc_id}\nDocument: {doc.text}"
            for doc in candidates
        ]
        encoded = self._tokenizer(
            [query] * len(texts),
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self._device)
        return model(**encoded).logits.view(-1)

    def log_prob_tensor(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        ranking: Sequence[str],
        model: Any,
    ) -> Any:
        available = list(candidates)
        selected: list[str] = []
        total = self._torch.zeros((), device=self._device)
        for doc_id in ranking:
            ids = [document.doc_id for document in available]
            if doc_id not in ids:
                raise ValueError("ranking contains a document outside candidates")
            scores = self._score_tensor(model, query, rewrites, available, selected)
            log_probs = self._torch.log_softmax(scores / self.temperature, dim=0)
            total = total + log_probs[ids.index(doc_id)]
            selected.append(doc_id)
            available = [document for document in available if document.doc_id != doc_id]
        return total


@dataclass
class TransformersProbabilityReader:
    """Frozen reader exposing answer text and normalized gold likelihood."""

    model_name: str
    cache_dir: str | None = None
    max_context_chars: int = 5000
    max_new_tokens: int = 64
    reader_language: str = "auto"
    prompt_dir: str | None = None
    reader_system_prompt: str = ""
    no_evidence_system_prompt: str = ""
    no_evidence_system_prompt_zh: str = ""

    def __post_init__(self) -> None:
        torch, model_classes, _peft_runtime = _load_runtime()
        model_cls, _sequence_cls, tokenizer_cls = model_classes
        self._torch = torch
        self._tokenizer = tokenizer_cls.from_pretrained(self.model_name, cache_dir=self.cache_dir, trust_remote_code=True)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = model_cls.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self._device = next(self._model.parameters()).device
        self._model.eval()
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)
        if not self.reader_system_prompt:
            self.reader_system_prompt = load_prompt("reader_en", prompt_dir=self.prompt_dir)
        if not self.no_evidence_system_prompt:
            self.no_evidence_system_prompt = load_prompt("no_evidence_reader", prompt_dir=self.prompt_dir)
        if not self.no_evidence_system_prompt_zh:
            self.no_evidence_system_prompt_zh = load_prompt("no_evidence_reader_zh", prompt_dir=self.prompt_dir)

    def answer(
        self,
        query: str,
        context: Any,
        documents: Sequence[RetrievedDocument],
        gold_answer: str,
    ) -> ReaderOutput:
        prompt = self._prompt(query, documents)
        encoded = self._tokenizer(prompt, return_tensors="pt").to(self._device)
        with self._torch.no_grad():
            generated = self._model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        answer = self._tokenizer.decode(generated[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        probability, token_log_probs = self._gold_probability(prompt, gold_answer)
        return ReaderOutput(answer=answer, gold_probability=probability, gold_token_log_probs=token_log_probs)

    def _gold_probability(self, prompt: str, gold_answer: str) -> tuple[float, tuple[float, ...]]:
        prompt_ids = self._tokenizer(prompt, return_tensors="pt")["input_ids"].to(self._device)
        answer_ids = self._tokenizer(gold_answer, return_tensors="pt", add_special_tokens=False)["input_ids"].to(
            self._device
        )
        full_ids = self._torch.cat([prompt_ids, answer_ids], dim=1)
        with self._torch.no_grad():
            logits = self._model(input_ids=full_ids).logits[:, :-1, :]
            target = full_ids[:, 1:]
            token_log_probs = self._torch.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        continuation = token_log_probs[:, prompt_ids.shape[1] - 1 :]
        # Eq. (20) uses the probability of the complete gold answer. Clamp
        # only for numerical safety before exponentiating a long sequence.
        log_probability = continuation.sum().clamp(min=-50.0, max=0.0)
        probability = float(self._torch.exp(log_probability).item()) if continuation.numel() else 0.0
        return probability, tuple(float(value) for value in continuation[0].tolist())

    def _prompt(self, query: str, documents: Sequence[RetrievedDocument]) -> str:
        evidence = "\n\n".join(
            f"[{document.doc_id}] {document.text[: self.max_context_chars]}" for document in documents
        )
        language = self.reader_language
        if language == "auto":
            language = "zh" if any("\u4e00" <= char <= "\u9fff" for char in query) else "en"
        if language == "zh" and not documents:
            system = self.no_evidence_system_prompt_zh
        elif language == "zh":
            system = load_prompt("reader_zh_paper", prompt_dir=self.prompt_dir)
        elif not documents:
            system = self.no_evidence_system_prompt
        else:
            system = self.reader_system_prompt
        if language == "zh" and self.reader_system_prompt == load_prompt("reader_zh_paper", prompt_dir=self.prompt_dir):
            user = load_prompt("reader_user_zh_paper", prompt_dir=self.prompt_dir)
            user = user.replace("[QUESTION]", str(query)).replace("[TOP-5 DOCUMENTS]", evidence)
            return f"{system}\n\n{user}"
        return f"{system}\n\nQuestion: {query}\nEvidence:\n{evidence}\nAnswer:"
