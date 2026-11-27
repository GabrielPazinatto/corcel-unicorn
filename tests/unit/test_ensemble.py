"""Unit tests for EnsembleReranker in src/rerankers/ensemble.py."""

import pytest

from src.rerankers.base import HeuristicScorer
from src.rerankers.ensemble import EnsembleReranker
from tests.mocks.dummy_rerankers import DummyCausalReranker, DummyMLMReranker


def test_ensemble_weighted_score_combination():
    scorer = HeuristicScorer(adaptive=False)
    bert = DummyMLMReranker(heuristic_scorer=scorer)
    qwen = DummyCausalReranker(heuristic_scorer=scorer)
    ensemble = EnsembleReranker(
        weight_bert=0.6,
        weight_qwen=0.4,
        heuristic_scorer=scorer,
        bert_reranker=bert,
        qwen_reranker=qwen,
    )

    assert ensemble.mask_token == "<SLOT>"

    pool = ["português", "portuguesa", "carro"]
    scored = ensemble.score_batch(["eu falo <SLOT> bem"], [pool], ["portugués"])[0]
    by_term = {c.term: c for c in scored}

    best = by_term["português"]
    expected_ctx = 0.6 * best.bert_score + 0.4 * best.qwen_score
    assert best.context_score == pytest.approx(expected_ctx)
    assert best.final_score == pytest.approx(best.context_score + best.heuristic_score)
    assert scored[0].term == "português"


def test_ensemble_empty_batch():
    scorer = HeuristicScorer(adaptive=False)
    ensemble = EnsembleReranker(
        bert_reranker=DummyMLMReranker(heuristic_scorer=scorer),
        qwen_reranker=DummyCausalReranker(heuristic_scorer=scorer),
        heuristic_scorer=scorer,
    )
    assert ensemble.score_batch([], [], []) == []
