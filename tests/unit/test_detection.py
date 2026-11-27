"""Unit tests for Stage 1 detection metrics and tabular detector in src/detection/."""

import numpy as np
import pytest

from src.detection.metrics import DetectionMetrics, compute_detection_metrics, find_optimal_threshold
from src.detection.tabular import TabularErrorDetector, strip_accents
from tests.fixtures.data_builders import make_detection_features_df


def test_strip_accents():
    assert strip_accents("português") == "portugues"
    assert strip_accents("ação") == "acao"
    assert strip_accents("coração") == "coracao"


def test_compute_detection_metrics_and_f2_threshold():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 1, 0, 0])

    metrics = compute_detection_metrics(y_true, y_pred, beta=2.0)
    assert isinstance(metrics, DetectionMetrics)
    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.recall == pytest.approx(2 / 3)
    assert metrics.f2 == pytest.approx(2 / 3)
    assert metrics.support_pos == 3
    assert metrics.support_total == 6
    assert "DummyModel" in metrics.summary_row("DummyModel")

    y_probs = np.array([0.9, 0.4, 0.25, 0.2, 0.1, 0.05])
    best_th, best_m = find_optimal_threshold(y_true, y_probs, beta=2.0)
    assert 0.05 <= best_th <= 0.95
    assert best_m.f2 >= 0.8


def test_compute_detection_metrics_length_mismatch_raises():
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_detection_metrics([1, 0], [1])


def test_tabular_error_detector_evaluate_cv():
    df_feats = make_detection_features_df(n_texts=20, tokens_per_text=12)
    detector = TabularErrorDetector(random_state=42)
    thresh, metrics, importances, oof_probs = detector.evaluate_cv(df_feats, n_splits=5, beta=2.0)

    assert 0.05 <= thresh <= 0.95
    assert isinstance(metrics, DetectionMetrics)
    assert metrics.f2 > 0.7
    assert oof_probs.shape == (len(df_feats),)
    assert len(importances) == 18
