"""Assertion helpers for Stage 2 evaluation dictionaries."""


def assert_valid_metrics(metrics: dict, expected_n: int | None = None) -> None:
    """Verify structural and numerical invariants on evaluate_predictions output."""
    required_keys = [
        "n_samples",
        "n_unique_tokens",
        "top_1",
        "top_3",
        "top_5",
        "top_7",
        "mrr_7",
        "mean_rank_7",
        "macro_top_1",
        "macro_top_7",
        "macro_mrr_7",
        "macro_mean_rank_7",
    ]
    for key in required_keys:
        assert key in metrics, f"Missing metric key: {key}"

    if expected_n is not None:
        assert metrics["n_samples"] == expected_n

    for rate_key in ("top_1", "top_3", "top_5", "top_7", "mrr_7", "macro_top_1", "macro_top_7"):
        assert 0.0 <= metrics[rate_key] <= 1.0, f"Out-of-range metric {rate_key}: {metrics[rate_key]}"

    assert metrics["top_1"] <= metrics["top_3"] <= metrics["top_5"] <= metrics["top_7"]
