"""Unit tests for benchmarks/spot_check_classifiers.py."""

from benchmarks.spot_check_classifiers import (
    build_models_dict,
    generate_markdown_report,
    run_spot_check,
)
from tests.fixtures.data_builders import make_detection_features_df


def test_build_models_dict_presets():
    core = build_models_dict(preset="core")
    all_models = build_models_dict(preset="all")
    filtered = build_models_dict(selected_names=["Logistic"])

    assert len(core) == 5
    assert len(all_models) >= 9
    assert list(filtered.keys()) == ["Logistic Regression"]


def test_run_spot_check_and_markdown_report(tmp_path):
    df_feats = make_detection_features_df(n_texts=8, tokens_per_text=6)
    models = build_models_dict(selected_names=["Logistic"])
    results, runtimes = run_spot_check(df_feats, models, n_splits=4, beta=2.0)

    assert "Logistic Regression" in results
    assert len(results["Logistic Regression"]) == 4
    assert runtimes["Logistic Regression"] >= 0.0

    report_path = tmp_path / "spot_check.md"
    content = generate_markdown_report(results, runtimes, report_path, n_splits=4, beta=2.0)
    assert report_path.exists()
    assert "| Classifier |" in content
    assert "**Logistic Regression**" in content
