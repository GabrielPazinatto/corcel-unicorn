"""Unit tests for LogLinearReranker and feature enrichment in src/rerankers/log_linear.py."""

import numpy as np
import pytest

from src.rerankers.log_linear import (
    CORE_LOG_LINEAR_FEATURES,
    EXTENDED_LOG_LINEAR_FEATURES,
    RANK_AUGMENTED_LOG_LINEAR_FEATURES,
    LogLinearReranker,
    _build_grouped_pools,
    enrich_candidate_features,
    evaluate_log_linear_cv,
)
from tests.fixtures.data_builders import make_candidate_scores_df
from tests.mocks.assertions import assert_valid_metrics


def test_feature_sets_and_enrichment():
    assert len(CORE_LOG_LINEAR_FEATURES) == 4
    assert len(EXTENDED_LOG_LINEAR_FEATURES) == 6
    assert len(RANK_AUGMENTED_LOG_LINEAR_FEATURES) == 7
    assert RANK_AUGMENTED_LOG_LINEAR_FEATURES[-1] == "inv_sqrt_rank"

    df_raw = make_candidate_scores_df(n_instances=6)
    df_feat = enrich_candidate_features(df_raw, vocab_freqs={"português": 5000, "também": 8000})

    for col in RANK_AUGMENTED_LOG_LINEAR_FEATURES:
        assert col in df_feat.columns

    # accent-only pair: português -> português
    accent_rows = df_feat[(df_feat["orig"] == "portugués") & (df_feat["cand"] == "português")]
    assert (accent_rows["is_accent_only"] == 1.0).all()
    assert np.allclose(accent_rows["neg_edit_dist"], -1.0)


def test_log_linear_fit_predict_and_sentinel_imputation():
    df_feat = enrich_candidate_features(make_candidate_scores_df(n_instances=8), vocab_freqs={})
    df_feat.loc[0, "s_bert"] = -999.0  # simulate failed/OOV score sentinel

    grouped = _build_grouped_pools(
        df_feat.sort_values(["instance_id", "retriever_rank"]).reset_index(drop=True),
        RANK_AUGMENTED_LOG_LINEAR_FEATURES,
    )

    model = LogLinearReranker(feature_cols=RANK_AUGMENTED_LOG_LINEAR_FEATURES, l2_reg=1e-2)
    model.fit(grouped.X, grouped.starts, grouped.ends, grouped.gold_offsets)
    assert model.weights_ is not None

    scores = model.score_features(grouped.X)
    assert scores.shape == (len(grouped.X),)
    assert np.all(np.isfinite(scores))


def test_log_linear_unfitted_raises():
    model = LogLinearReranker()
    with pytest.raises(RuntimeError, match="must be fitted"):
        model.score_features(np.zeros((2, len(RANK_AUGMENTED_LOG_LINEAR_FEATURES))))


def test_evaluate_log_linear_cv_group_kfold():
    df_feat = enrich_candidate_features(make_candidate_scores_df(n_instances=10), vocab_freqs={})
    report = evaluate_log_linear_cv(
        df_feat,
        feature_cols=RANK_AUGMENTED_LOG_LINEAR_FEATURES,
        n_splits=5,
        l2_reg=1e-2,
        n_total_dataset=12,
    )
    assert report["n_eval"] == 10
    assert report["n_total"] == 12
    assert_valid_metrics(report["pool_metrics"], expected_n=10)
    assert set(report["weights_raw_mean"].keys()) == set(RANK_AUGMENTED_LOG_LINEAR_FEATURES)
    assert report["full_top_1"] == pytest.approx(report["pool_metrics"]["top_1"] * (10 / 12))
