"""Unit tests for BaseReranker and ScoredCandidate in src/rerankers/base.py."""

import pytest
from src.rerankers.base import HeuristicScorer, ScoredCandidate
from tests.mocks.dummy_rerankers import DummyCausalReranker, DummyMLMReranker


def test_format_masked_input():
    mlm = DummyMLMReranker()
    causal = DummyCausalReranker()
    assert mlm.format_masked_input(["eu", "falo"], ["muito", "bem"]) == "eu falo [MASK] muito bem"
    assert causal.format_masked_input(["eu"], ["bem"]) == "eu <MASK> bem"
    assert mlm.format_masked_input([], ["bem"]) == "[MASK] bem"


def test_rerank_pool_orders_by_final_score_and_respects_top_k():
    reranker = DummyMLMReranker(heuristic_scorer=HeuristicScorer(adaptive=False))
    pool = ["portuguesa", "português", "portugueses", "carro"]
    top = reranker.rerank_pool("eu falo [MASK] bem", pool, orig="portugués", top_k=2)
    assert len(top) == 2
    assert top[0] == "português"


def test_scored_candidate_is_frozen():
    sc = ScoredCandidate(
        term="português",
        context_score=-0.5,
        heuristic_score=2.3,
        final_score=1.8,
        retriever_rank=1,
        edit_distance=1,
    )
    with pytest.raises(Exception):
        sc.term = "outro"  # type: ignore[misc]
