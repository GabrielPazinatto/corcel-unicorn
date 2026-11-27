"""Unit tests for src/metrics.py."""

import pandas as pd
import pytest

from src.metrics import evaluate_predictions, extract_context_tokens, postprocess_suggestions
from tests.mocks.assertions import assert_valid_metrics


def test_postprocess_suggestions_deduplicates_lowercases_and_drops_orig():
    cands = ["Português", "portugués", "PORTUGUÊS", "", "portuguesa", "a", "b", "c", "d", "e", "f"]
    cleaned = postprocess_suggestions(cands, original_token="Portugués", max_k=5)
    assert cleaned == ["português", "portuguesa", "a", "b", "c"]


def test_extract_context_tokens_pre_and_post_windows():
    assert extract_context_tokens("um dois tres quatro cinco", window=3, side="pre") == [
        "tres",
        "quatro",
        "cinco",
    ]
    assert extract_context_tokens("Um Dois Tres Quatro", window=2, side="post") == [
        "um",
        "dois",
    ]
    assert extract_context_tokens(None, window=4, side="pre") == []
    assert extract_context_tokens("algum texto", window=0, side="pre") == []


def test_extract_context_tokens_invalid_side_raises():
    with pytest.raises(ValueError):
        extract_context_tokens("um dois", window=2, side="middle")


def test_evaluate_predictions_perfect_and_partial(sample_clean_df):
    preds = [
        ["português"],
        ["tampouco", "também"],
        ["melhores", "outro", "milhões"],
        ["errado"],
    ]
    metrics = evaluate_predictions(sample_clean_df, preds)
    assert_valid_metrics(metrics, expected_n=len(sample_clean_df))
    assert metrics["top_1"] == pytest.approx(1 / 4)
    assert metrics["top_3"] == pytest.approx(3 / 4)
    assert metrics["top_7"] == pytest.approx(3 / 4)
    expected_mrr = (1.0 + 0.5 + 1.0 / 3.0 + 0.0) / 4.0
    assert metrics["mrr_7"] == pytest.approx(expected_mrr)


def test_evaluate_predictions_length_mismatch_raises(sample_clean_df):
    with pytest.raises(AssertionError):
        evaluate_predictions(sample_clean_df, [["a"]])


def test_evaluate_predictions_empty_dataframe():
    empty_df = pd.DataFrame(columns=["original_token", "normalized_token"])
    metrics = evaluate_predictions(empty_df, [])
    assert metrics["n_samples"] == 0
    assert metrics["top_1"] == 0.0
