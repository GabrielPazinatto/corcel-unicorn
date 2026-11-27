"""
Masked Language Model (MLM) Reranker (BERTimbau Base).
"""

from typing import Any
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
from rapidfuzz.distance import Levenshtein

from src.config import MAX_SEQUENCE_LENGTH
from src.rerankers.base import BaseReranker, HeuristicScorer, ScoredCandidate


class MLMReranker(BaseReranker):
    """
    Reranker for bidirectional masked language models (BERTimbau Base).
    Scores candidates using the log-softmax probability of their first WordPiece
    sub-token at the masked target position.
    """

    def __init__(
        self,
        model_name: str = "neuralmind/bert-base-portuguese-cased",
        heuristic_scorer: HeuristicScorer | None = None,
        device: str = "cpu",
        dtype: Any = None,
    ) -> None:
        super().__init__(model_name=model_name, heuristic_scorer=heuristic_scorer)
        self.device = device
        if dtype is None:
            dtype = torch.bfloat16 if "cuda" in device else torch.float32
        print(f"Loading MLM model and tokenizer: {model_name} on {device} ({dtype})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name, dtype=dtype)
        self.model.to(device)
        self.model.eval()

        self._mask_token = self.tokenizer.mask_token
        self._mask_token_id = self.tokenizer.mask_token_id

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

        enc = self.tokenizer(
            batch_masked_texts,
            padding=True,
            truncation=True,
            max_length=MAX_SEQUENCE_LENGTH,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits

        batch_scored_results: list[list[ScoredCandidate]] = []

        for b_idx in range(b_size):
            pool = batch_pools[b_idx]
            orig = batch_origs[b_idx]

            mask_positions = torch.where(enc["input_ids"][b_idx] == self._mask_token_id)[0]
            if len(mask_positions) == 0:
                scored_fallback = [
                    ScoredCandidate(
                        term=c,
                        context_score=-999.0,
                        heuristic_score=self.heuristic_scorer.compute(orig, c, r),
                        final_score=self.heuristic_scorer.compute(orig, c, r) - 999.0,
                        retriever_rank=r,
                        edit_distance=int(Levenshtein.distance(orig, c)),
                    )
                    for r, c in enumerate(pool, start=1)
                ]
                batch_scored_results.append(scored_fallback)
                continue

            m_pos = mask_positions[0].item()
            lp = torch.log_softmax(logits[b_idx, m_pos, :], dim=-1).cpu().float().numpy()

            scored_candidates: list[ScoredCandidate] = []
            for rank, cand in enumerate(pool, start=1):
                t_ids = self.tokenizer.encode(cand, add_special_tokens=False)
                ctx_score = -999.0 if len(t_ids) == 0 else float(lp[t_ids[0]])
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
