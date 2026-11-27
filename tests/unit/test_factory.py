"""Unit tests for RerankerFactory and MODEL_REGISTRY in src/rerankers/factory.py."""

from src.rerankers.factory import MODEL_REGISTRY, RerankerFactory


def test_model_registry_contains_only_paper_models():
    expected_keys = {
        "bertimbau-base",
        "neuralmind/bert-base-portuguese-cased",
        "qwen2.5-0.5b",
        "Qwen/Qwen2.5-0.5B",
        "ensemble",
        "ensemble-bert-qwen",
    }
    assert set(MODEL_REGISTRY.keys()) == expected_keys


def test_resolve_identifier_types():
    assert RerankerFactory.resolve_identifier("bertimbau-base") == (
        "mlm",
        "neuralmind/bert-base-portuguese-cased",
    )
    assert RerankerFactory.resolve_identifier("qwen2.5-0.5b") == (
        "causal",
        "Qwen/Qwen2.5-0.5B",
    )
    assert RerankerFactory.resolve_identifier("ensemble-bert-qwen") == (
        "ensemble",
        "bertimbau+qwen2.5",
    )


def test_resolve_identifier_fallback_architecture_routing():
    assert RerankerFactory.resolve_identifier("custom/qwen-pt") == ("causal", "custom/qwen-pt")
    assert RerankerFactory.resolve_identifier("custom/bert-pt") == ("mlm", "custom/bert-pt")
    assert RerankerFactory.resolve_identifier("custom/ensemble-pt") == (
        "ensemble",
        "custom/ensemble-pt",
    )
