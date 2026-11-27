"""
Causal Language Model (Autoregressive) Reranker (Qwen 2.5 0.5B).
"""

from typing import Any
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rapidfuzz.distance import Levenshtein

from src.config import MAX_SEQUENCE_LENGTH
from src.rerankers.base import BaseReranker, HeuristicScorer, ScoredCandidate


class CausalLMReranker(BaseReranker):
    """
    Reranker for autoregressive causal language models (Qwen 2.5 0.5B).
    Computes the mean conditional log-probability across candidate sub-tokens
    plus the transition into the following token.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        heuristic_scorer: HeuristicScorer | None = None,
        device: str = "cpu",
        dtype: Any = None,
    ) -> None:
        super().__init__(model_name=model_name, heuristic_scorer=heuristic_scorer)
        self.device = device
        if dtype is None:
            dtype = torch.bfloat16 if "cuda" in device else torch.float32
        print(f"Loading Causal LM model and tokenizer: {model_name} on {device} ({dtype})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        self.model.to(device)
        self.model.eval()

        self._mask_token = "<|candidate_slot|>"

    @property
    def mask_token(self) -> str:
        return self._mask_token

    def score_batch(
        self,
        batch_masked_texts: list[str],
        batch_pools: list[list[str]],
        batch_origs: list[str],
    ) -> list[list[ScoredCandidate]]:
        b_size = len(batch_masked_texts)
        if b_size == 0:
            return []

        batch_scored_results: list[list[ScoredCandidate]] = []

        for b_idx in range(b_size):
            masked_text = batch_masked_texts[b_idx]
            pool = batch_pools[b_idx]
            orig = batch_origs[b_idx]

            parts = masked_text.split(self._mask_token)
            pre = parts[0].strip()
            post = parts[1].strip() if len(parts) > 1 else ""

            candidate_texts = [
                f"{pre} {c} {post}".strip() if post else f"{pre} {c}".strip()
                for c in pool
            ]

            enc = self.tokenizer(
                candidate_texts,
                padding=True,
                truncation=True,
                max_length=MAX_SEQUENCE_LENGTH,
                return_tensors="pt",
            ).to(self.device)

            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]

            with torch.no_grad():
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits

            shift_logits = logits[:, :-1, :]
            shift_log_probs = torch.log_softmax(shift_logits, dim=-1)

            scored_candidates: list[ScoredCandidate] = []

            for rank, cand in enumerate(pool, start=1):
                c_ids = self.tokenizer.encode(" " + cand, add_special_tokens=False)
                if len(c_ids) == 0:
                    c_ids = self.tokenizer.encode(cand, add_special_tokens=False)

                seq = input_ids[rank - 1].tolist()
                c_len = len(c_ids)

                match_pos = -1
                for p in range(len(seq) - c_len):
                    if seq[p : p + c_len] == c_ids:
                        match_pos = p
                        break

                if match_pos == -1 or match_pos == 0:
                    ctx_score = -999.0
                else:
                    eval_len = c_len + (1 if post else 0)
                    total_lp = 0.0
                    actual_tokens = 0

                    for j in range(eval_len):
                        token_pos = match_pos + j
                        if token_pos >= len(seq):
                            break
                        target_token = seq[token_pos]
                        pred_lp = shift_log_probs[rank - 1, token_pos - 1, target_token].item()
                        total_lp += pred_lp
                        actual_tokens += 1

                    ctx_score = float(total_lp / max(actual_tokens, 1))

                h_score = self.heuristic_scorer.compute(orig, cand, rank)
                final_score = ctx_score + h_score
                dist = int(Levenshtein.distance(orig, cand))

                scored_candidates.append(
                    ScoredCandidate(
                        term=cand,
                        context_score=ctx_score,
                        heuristic_score=h_score,
                        final_score=final_score,
                        retriever_rank=rank,
                        edit_distance=dist,
                    )
                )

            scored_candidates.sort(key=lambda x: x.final_score, reverse=True)
            batch_scored_results.append(scored_candidates)

        return batch_scored_results
