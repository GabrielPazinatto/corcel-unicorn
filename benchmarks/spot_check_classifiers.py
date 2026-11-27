#!/usr/bin/env python3
"""
Spot-checking benchmark suite for Stage 1 token error detection classifiers.

Evaluates multiple classifier families on the 18 tabular features using
5-fold GroupKFold grouped by text_id (default primary metric: F2).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import argparse
import sys
import time
import warnings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=UserWarning)

from src.config import (
    DEFAULT_DETECTION_BETA,
    DEFAULT_DETECTION_N_SPLITS,
    DEFAULT_LIGHTGBM_PARAMS,
    DEFAULT_RANDOM_STATE,
)
from src.detection.loader import CorcelTokenLoader
from src.detection.metrics import find_optimal_threshold
from src.detection.tabular import TabularFeatureExtractor

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


def build_models_dict(
    random_state: int = DEFAULT_RANDOM_STATE,
    preset: str = "core",
    selected_names: list[str] | None = None,
) -> dict[str, BaseEstimator]:
    """Instantiate classification algorithms across linear, tree, boosting, and MLP families."""
    all_models: dict[str, BaseEstimator] = {}

    all_models["Logistic Regression"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight=None, max_iter=1000, random_state=random_state, solver="lbfgs")),
    ])
    all_models["Linear Discriminant Analysis"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearDiscriminantAnalysis()),
    ])
    all_models["Gaussian Naive Bayes"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GaussianNB()),
    ])
    all_models["Decision Tree (d=10)"] = DecisionTreeClassifier(
        max_depth=10, class_weight=None, random_state=random_state,
    )
    all_models["Random Forest (100t)"] = RandomForestClassifier(
        n_estimators=100, max_depth=16, class_weight=None, random_state=random_state, n_jobs=-1,
    )
    all_models["Extra Trees (100t)"] = ExtraTreesClassifier(
        n_estimators=100, max_depth=16, class_weight=None, random_state=random_state, n_jobs=-1,
    )
    all_models["AdaBoost (50 est)"] = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=3, class_weight=None, random_state=random_state),
        n_estimators=50, learning_rate=0.1, random_state=random_state,
    )
    all_models["HistGradientBoosting (Sklearn)"] = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, class_weight=None, random_state=random_state,
    )

    if HAS_LIGHTGBM:
        lgb_params = dict(DEFAULT_LIGHTGBM_PARAMS)
        lgb_params["random_state"] = random_state
        lgb_params["verbose"] = -1
        lgb_params["n_jobs"] = -1
        all_models["LightGBM (Proposed)"] = lgb.LGBMClassifier(**lgb_params)
    else:
        all_models["LightGBM (Fallback HistGB)"] = HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, class_weight=None, random_state=random_state,
        )

    all_models["MLP Neural Net (64x32)"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=100, early_stopping=True,
            n_iter_no_change=5, random_state=random_state,
        )),
    ])

    if selected_names:
        lower_names = [n.lower() for n in selected_names]
        return {k: v for k, v in all_models.items() if any(ln in k.lower() for ln in lower_names)}

    if preset == "core":
        core_keys = [
            "Logistic Regression",
            "Linear Discriminant Analysis",
            "Random Forest (100t)",
            "HistGradientBoosting (Sklearn)",
            "LightGBM (Proposed)" if HAS_LIGHTGBM else "LightGBM (Fallback HistGB)",
        ]
        return {k: all_models[k] for k in core_keys if k in all_models}

    return all_models


def load_or_extract_features(
    cache_path: Path,
    max_texts: int | None = None,
    force_recompute: bool = False,
) -> pd.DataFrame:
    """Load cached 18-feature token DataFrame or extract from token loader."""
    if not force_recompute and cache_path.exists() and max_texts is None:
        return pd.read_pickle(cache_path)

    loader = CorcelTokenLoader()
    df_tokens = loader.load_tokens(use_cache=True, only_words=True, max_texts=max_texts)
    df_feats = TabularFeatureExtractor().extract_features(df_tokens)

    if max_texts is None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df_feats.to_pickle(cache_path)

    return df_feats


def run_spot_check(
    df_feats: pd.DataFrame,
    models: dict[str, BaseEstimator],
    n_splits: int = DEFAULT_DETECTION_N_SPLITS,
    beta: float = DEFAULT_DETECTION_BETA,
) -> tuple[dict[str, list[dict[str, float]]], dict[str, float]]:
    """Run GroupKFold cross-validation across all classifiers."""
    feature_cols = [c for c in df_feats.columns if c not in ("text_id", "target")]
    X = df_feats[feature_cols].values
    y = df_feats["target"].values
    groups = df_feats["text_id"].values
    gkf = GroupKFold(n_splits=n_splits)

    results: dict[str, list[dict[str, float]]] = defaultdict(list)
    runtimes: dict[str, float] = {}

    for name, clf in models.items():
        t0 = time.time()
        for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups), 1):
            clf.fit(X[train_idx], y[train_idx])
            if hasattr(clf, "predict_proba"):
                val_probs = clf.predict_proba(X[val_idx])[:, 1]
            elif hasattr(clf, "decision_function"):
                val_probs = 1.0 / (1.0 + np.exp(-clf.decision_function(X[val_idx])))
            else:
                val_probs = clf.predict(X[val_idx]).astype(float)

            thresh, metrics = find_optimal_threshold(y[val_idx], val_probs, beta=beta)
            try:
                auc_score = float(roc_auc_score(y[val_idx], val_probs))
            except Exception:
                auc_score = 0.5

            results[name].append({
                "fold": fold_idx,
                "threshold": thresh,
                "fbeta": metrics.fbeta,
                "f05": metrics.f05,
                "f2": metrics.f2,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "accuracy": metrics.accuracy,
                "roc_auc": auc_score,
            })
        runtimes[name] = time.time() - t0

    return results, runtimes


def plot_spot_check_boxplots(
    results: dict[str, list[dict[str, float]]],
    output_path: Path,
    beta: float = DEFAULT_DETECTION_BETA,
) -> None:
    """Generate 4-panel comparison boxplot figure across CV folds."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fb_key = "fbeta" if any("fbeta" in r for recs in results.values() for r in recs) else "f05"
    sorted_models = sorted(results.keys(), key=lambda m: np.mean([r[fb_key] for r in results[m]]))

    metrics_config = [
        (fb_key, f"F{beta:g} Score (beta={beta:g})", True),
        ("precision", "Precision", True),
        ("recall", "Recall", True),
        ("roc_auc", "ROC-AUC", False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, max(8, int(len(sorted_models) * 1.1))), dpi=200)
    for ax, (metric_key, title_str, is_pct) in zip(axes.flatten(), metrics_config):
        mult = 100.0 if is_pct else 1.0
        data_to_plot = [[r[metric_key] * mult for r in results[name]] for name in sorted_models]
        labels = [
            f"{name} ({np.mean(v):.1f}%)" if is_pct else f"{name} ({np.mean(v):.3f})"
            for name, v in zip(sorted_models, data_to_plot)
        ]
        ax.boxplot(data_to_plot, orientation="horizontal", tick_labels=labels, widths=0.55)
        ax.set_title(title_str, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def generate_markdown_report(
    results: dict[str, list[dict[str, float]]],
    runtimes: dict[str, float],
    output_path: Path,
    n_splits: int,
    beta: float = DEFAULT_DETECTION_BETA,
) -> str:
    """Generate and write formatted Markdown summary table."""
    fb_key = "fbeta" if any("fbeta" in r for recs in results.values() for r in recs) else "f05"
    fb_label = f"F_{{{beta:g}}}"
    lines = [
        "# Stage 1 Classifier Spot-Check Report\n",
        f"> GroupKFold ($K={n_splits}$) | Primary metric: ${fb_label}$\n",
        f"| Classifier | ${fb_label}$ (%) | Precision (%) | Recall (%) | $F_1$ (%) | ROC-AUC | Runtime (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    sorted_names = sorted(results.keys(), key=lambda m: np.mean([r[fb_key] for r in results[m]]), reverse=True)
    for name in sorted_names:
        recs = results[name]
        lines.append(
            f"| **{name}** | "
            f"{np.mean([r[fb_key] for r in recs])*100:.2f} ± {np.std([r[fb_key] for r in recs])*100:.2f} | "
            f"{np.mean([r['precision'] for r in recs])*100:.2f} ± {np.std([r['precision'] for r in recs])*100:.2f} | "
            f"{np.mean([r['recall'] for r in recs])*100:.2f} ± {np.std([r['recall'] for r in recs])*100:.2f} | "
            f"{np.mean([r['f1'] for r in recs])*100:.2f} ± {np.std([r['f1'] for r in recs])*100:.2f} | "
            f"{np.mean([r['roc_auc'] for r in recs]):.4f} ± {np.std([r['roc_auc'] for r in recs]):.4f} | "
            f"{runtimes.get(name, 0.0):.1f}s |"
        )
    content = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 classifier spot-check benchmark.")
    parser.add_argument("--preset", choices=["core", "all"], default="all")
    parser.add_argument("--models", type=str, default=None)
    parser.add_argument("--n-splits", type=int, default=DEFAULT_DETECTION_N_SPLITS)
    parser.add_argument("--max-texts", type=int, default=None)
    parser.add_argument("--cache-path", type=str, default="data/detection_features_cache.pkl.gz")
    parser.add_argument("--plot-path", type=str, default="results/spot_check_boxplots.png")
    parser.add_argument("--report-path", type=str, default="results/spot_check_results.md")
    args = parser.parse_args()

    selected = [m.strip() for m in args.models.split(",")] if args.models else None
    df_feats = load_or_extract_features(Path(args.cache_path), max_texts=args.max_texts)
    models = build_models_dict(preset=args.preset, selected_names=selected)
    results, runtimes = run_spot_check(df_feats, models, n_splits=args.n_splits)
    plot_spot_check_boxplots(results, Path(args.plot_path))
    report = generate_markdown_report(results, runtimes, Path(args.report_path), n_splits=args.n_splits)
    print(report)


if __name__ == "__main__":
    main()
