"""Unit tests for HeuristicScorer in src/rerankers/base.py."""

import pytest
from src.expansion import KNOWN_COGNATE_PAIRS
from src.rerankers.base import HeuristicScorer


def test_heuristic_scorer_formula_and_monotonicity():
    scorer = HeuristicScorer(rank_weight=3.5, rank_decay=0.5, edit_dist_weight=1.2, adaptive=False)
    s_close_rank1 = scorer.compute("portugués", "português", rank=1)
    s_close_rank4 = scorer.compute("portugués", "português", rank=4)
    s_far_rank1 = scorer.compute("portugués", "portuguesa", rank=1)

    assert s_close_rank1 == pytest.approx(3.5 - 1.2)
    assert s_close_rank4 == pytest.approx(3.5 / 2.0 - 1.2)
    assert s_close_rank1 > s_close_rank4
    assert s_close_rank1 > s_far_rank1


def test_heuristic_scorer_adaptive_cognate_boost():
    fixed = HeuristicScorer(adaptive=False)
    adaptive = HeuristicScorer(adaptive=True)

    cognate_pair = next(((o, c) for o, c in KNOWN_COGNATE_PAIRS if len(o) > 2), None)
    assert cognate_pair is not None
    orig, cand = cognate_pair

    s_fixed = fixed.compute(orig, cand, rank=1)
    s_adaptive = adaptive.compute(orig, cand, rank=1)
    assert s_adaptive >= s_fixed
