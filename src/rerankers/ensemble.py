"""
Ensemble reranker combining Bidirectional MLM (BERTimbau Base) and Causal LM (Qwen 2.5 0.5B).
"""

from typing import Any
from rapidfuzz.distance import Levenshtein

from src.rerankers.base import BaseReranker, HeuristicScorer, ScoredCandidate
from src.rerankers.causal import CausalLMReranker
from src.rerankers.mlm import MLMReranker


class EnsembleReranker(BaseReranker):
    """
    Combines BERTimbau Base (MLM) and Qwen 2.5 0.5B (Causal LM) contextual scores
    with heuristic orthographic and lexical anchoring.
    """

    def __init__(
        self,
        weight_bert: float = 0.5,
        weight_qwen: float = 0.5,
        bert_model: str = "neuralmind/bert-base-portuguese-cased",
        qwen_model: str = "Qwen/Qwen2.5-0.5B",
        heuristic_scorer: HeuristicScorer | None = None,
        device: str = "cpu",
        dtype: Any = None,
        bert_reranker: BaseReranker | None = None,
        qwen_reranker: BaseReranker | None = None,
    ) -> None:
        super().__init__(
            model_name=f"Ensemble({bert_model}+{qwen_model})",
            heuristic_scorer=heuristic_scorer,
        )
        self.weight_bert = weight_bert
        self.weight_qwen = weight_qwen
        self.device = device

        if bert_reranker is not None and qwen_reranker is not None:
            self.bert = bert_reranker
            self.qwen = qwen_reranker
        else:
            print(
                f"Initializing Ensemble Reranker (weights: BERT={weight_bert:.2f}, Qwen={weight_qwen:.2f}):"
            )
            self.bert = bert_reranker or MLMReranker(
                model_name=bert_model,
                heuristic_scorer=self.heuristic_scorer,
                device=device,
                dtype=dtype,
            )
            self.qwen = qwen_reranker or CausalLMReranker(
                model_name=qwen_model,
                heuristic_scorer=self.heuristic_scorer,
                device=device,
                dtype=dtype,
            )

    @property
    def mask_token(self) -> str:
        return "<SLOT>"

    def score_batch(
        self,
        batch_masked_texts: list[str],
        batch_pools: list[list[str]],
        batch_origs: list[str],
    ) -> list[list[ScoredCandidate]]:
        """Score candidates using weighted BERTimbau + Qwen 2.5 likelihoods."""
        b_size = len(batch_masked_texts)
        if b_size == 0:
            return []

        texts_bert = [t.replace(self.mask_token, self.bert.mask_token) for t in batch_masked_texts]
        texts_qwen = [t.replace(self.mask_token, self.qwen.mask_token) for t in batch_masked_texts]

        res_bert = self.bert.score_batch(texts_bert, batch_pools, batch_origs)
        res_qwen = self.qwen.score_batch(texts_qwen, batch_pools, batch_origs)

        batch_scored_results: list[list[ScoredCandidate]] = []

        for b_idx in range(b_size):
            pool = batch_pools[b_idx]
            orig = batch_origs[b_idx]

            scores_bert_map = {c.term: c.context_score for c in res_bert[b_idx]}
            scores_qwen_map = {c.term: c.context_score for c in res_qwen[b_idx]}

            ensemble_candidates: list[ScoredCandidate] = []
            for rank, cand in enumerate(pool, start=1):
                ctx_bert = scores_bert_map.get(cand, -999.0)
                ctx_qwen = scores_qwen_map.get(cand, -999.0)
                ctx_score = (self.weight_bert * ctx_bert) + (self.weight_qwen * ctx_qwen)

                h_score = self.heuristic_scorer.compute(orig, cand, rank)
                final_score = ctx_score + h_score
                dist = int(Levenshtein.distance(orig, cand))

                ensemble_candidates.append(
                    ScoredCandidate(
                        term=cand,
                        context_score=ctx_score,
                        heuristic_score=h_score,
                        final_score=final_score,
                        retriever_rank=rank,
                        edit_distance=dist,
                        bert_score=ctx_bert,
                        qwen_score=ctx_qwen,
                    )
                )

            ensemble_candidates.sort(key=lambda c: c.final_score, reverse=True)
            batch_scored_results.append(ensemble_candidates)

        return batch_scored_results
