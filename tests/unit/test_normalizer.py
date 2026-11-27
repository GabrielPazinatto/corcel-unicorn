"""Unit tests for UnicornNormalizer in src/normalizer.py."""

from src.normalizer import UnicornNormalizer
from src.rerankers.base import HeuristicScorer
from tests.mocks.dummy_rerankers import DummyMLMReranker, DummyRetriever


def test_unicorn_normalizer_suggest_returns_ranked_candidates():
    retriever = DummyRetriever(fixed_pool=["portuguesa", "português", "carro"])
    reranker = DummyMLMReranker(heuristic_scorer=HeuristicScorer(adaptive=False))
    normalizer = UnicornNormalizer(
        retriever=retriever,
        reranker=reranker,
        context_window=3,
        retriever_k=10,
    )

    suggestions = normalizer.suggest(
        original_token="portugués",
        pre_context="eu realmente gosto muito de",
        post_context="porque é uma língua bonita",
        top_k=2,
    )

    assert len(suggestions) == 2
    assert suggestions[0] == "português"
    assert retriever.calls[0]["pre_tokens"] == ["gosto", "muito", "de"]
    assert retriever.calls[0]["post_tokens"] == ["porque", "é", "uma"]


def test_unicorn_normalizer_empty_pool_returns_empty():
    retriever = DummyRetriever(fixed_pool=[])
    reranker = DummyMLMReranker()
    normalizer = UnicornNormalizer(retriever=retriever, reranker=reranker)
    assert normalizer.suggest("portugués", ["eu"], ["bem"]) == []
