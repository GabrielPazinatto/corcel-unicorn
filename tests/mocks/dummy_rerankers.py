"""Lightweight deterministic mocks for neural rerankers and Stage 2A retriever."""

from rapidfuzz.distance import Levenshtein
from src.rerankers.base import BaseReranker, HeuristicScorer, ScoredCandidate


class DummyMLMReranker(BaseReranker):
    """Deterministic MLM-style mock reranker favoring lower edit distance and earlier rank."""

    def __init__(
        self,
        model_name: str = "dummy-bertimbau",
        heuristic_scorer: HeuristicScorer | None = None,
    ) -> None:
        super().__init__(model_name=model_name, heuristic_scorer=heuristic_scorer)

    @property
    def mask_token(self) -> str:
        return "[MASK]"

    def score_batch(
        self,
        batch_masked_texts: list[str],
        batch_pools: list[list[str]],
        batch_origs: list[str],
    ) -> list[list[ScoredCandidate]]:
        results: list[list[ScoredCandidate]] = []
        for pool, orig in zip(batch_pools, batch_origs):
            row_scored: list[ScoredCandidate] = []
            for rank, cand in enumerate(pool, start=1):
                dist = Levenshtein.distance(orig, cand)
                ctx_score = -0.5 * dist - 0.1 * rank
                h_score = self.heuristic_scorer.compute(orig, cand, rank)
                row_scored.append(
                    ScoredCandidate(
                        term=cand,
                        context_score=ctx_score,
                        heuristic_score=h_score,
                        final_score=ctx_score + h_score,
                        retriever_rank=rank,
                        edit_distance=dist,
                        bert_score=ctx_score,
                    )
                )
            row_scored.sort(key=lambda c: c.final_score, reverse=True)
            results.append(row_scored)
        return results


class DummyCausalReranker(BaseReranker):
    """Deterministic causal-style mock reranker."""

    def __init__(
        self,
        model_name: str = "dummy-qwen",
        heuristic_scorer: HeuristicScorer | None = None,
    ) -> None:
        super().__init__(model_name=model_name, heuristic_scorer=heuristic_scorer)

    @property
    def mask_token(self) -> str:
        return "<MASK>"

    def score_batch(
        self,
        batch_masked_texts: list[str],
        batch_pools: list[list[str]],
        batch_origs: list[str],
    ) -> list[list[ScoredCandidate]]:
        results: list[list[ScoredCandidate]] = []
        for pool, orig in zip(batch_pools, batch_origs):
            row_scored: list[ScoredCandidate] = []
            for rank, cand in enumerate(pool, start=1):
                dist = Levenshtein.distance(orig, cand)
                ctx_score = -1.0 * dist - 0.05 * rank
                h_score = self.heuristic_scorer.compute(orig, cand, rank)
                row_scored.append(
                    ScoredCandidate(
                        term=cand,
                        context_score=ctx_score,
                        heuristic_score=h_score,
                        final_score=ctx_score + h_score,
                        retriever_rank=rank,
                        edit_distance=dist,
                        qwen_score=ctx_score,
                    )
                )
            row_scored.sort(key=lambda c: c.final_score, reverse=True)
            results.append(row_scored)
        return results


class DummyRetriever:
    """Mock Stage 2A retriever returning fixed candidate lists without JamSpell."""

    def __init__(self, fixed_pool: list[str] | None = None) -> None:
        self.fixed_pool = (
            ["português", "portuguesa", "portugueses"] if fixed_pool is None else fixed_pool
        )
        self.calls: list[dict] = []

    def retrieve(self, orig: str, pre_tokens, post_tokens, max_k: int = 20) -> list[str]:
        self.calls.append(
            {
                "orig": orig,
                "pre_tokens": list(pre_tokens),
                "post_tokens": list(post_tokens),
                "max_k": max_k,
            }
        )
        return self.fixed_pool[:max_k]
