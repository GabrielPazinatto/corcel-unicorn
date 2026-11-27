"""Unit tests for RerankerEvaluator in src/rerankers/evaluator.py."""

import json
import pandas as pd

from src.rerankers.evaluator import RerankerEvaluator
from tests.mocks.assertions import assert_valid_metrics
from tests.mocks.dummy_rerankers import DummyMLMReranker


def test_evaluator_runs_end_to_end_with_cached_pools(
    tmp_path, temp_dataset_csv, sample_pools, monkeypatch
):
    cache_path = tmp_path / "pools.json"
    cache_path.write_text(json.dumps(sample_pools), encoding="utf-8")

    preds_path = tmp_path / "preds.csv"
    scores_path = tmp_path / "scores.csv"

    evaluator = RerankerEvaluator(batch_size=2, context_window=4, cache_pools=True)
    result = evaluator.run_evaluation(
        reranker=DummyMLMReranker(),
        dataset_path=temp_dataset_csv,
        cache_path=cache_path,
        save_predictions_path=preds_path,
        save_scores_path=scores_path,
        log_interval_batches=1,
    )

    assert result["n_eval"] == 4
    assert result["n_total"] == 4
    assert_valid_metrics(result["res_baseline"], expected_n=4)
    assert_valid_metrics(result["res_pure"], expected_n=4)
    assert_valid_metrics(result["res_hybrid"], expected_n=4)

    assert preds_path.exists()
    df_scores = pd.read_csv(scores_path)
    assert "heuristic_score" in df_scores.columns
    assert "prior_score" not in df_scores.columns
    assert len(df_scores) == sum(len(p) for p in sample_pools)
