"""
CLI runner for UNICORN Stage 1 error detection (Hunspell baseline vs. LightGBM).

Usage:
    python -m src.detection.runner --mode all
    python -m src.detection.runner --mode lightgbm --n-splits 5
"""

import argparse
import time
import pandas as pd

from src.config import (
    DEFAULT_DETECTION_BETA,
    DEFAULT_DETECTION_N_SPLITS,
    HUNSPELL_AFF,
    HUNSPELL_DIC,
)
from src.detection.loader import CorcelTokenLoader
from src.detection.metrics import DetectionMetrics, compute_detection_metrics
from src.detection.tabular import TabularErrorDetector, TabularFeatureExtractor


def run_hunspell_baseline(df_tokens: pd.DataFrame) -> DetectionMetrics:
    """Evaluate deterministic Hunspell (pt_BR) lookup baseline on word tokens."""
    import hunspell

    hs = hunspell.HunSpell(str(HUNSPELL_DIC), str(HUNSPELL_AFF))
    words = df_tokens["token_text"].values
    y_true = df_tokens["to_be_normalized"].values
    y_pred = [not hs.spell(str(w)) for w in words]
    return compute_detection_metrics(y_true, y_pred, beta=DEFAULT_DETECTION_BETA)


def run_lightgbm_detector(
    df_tokens: pd.DataFrame,
    n_splits: int = DEFAULT_DETECTION_N_SPLITS,
) -> tuple[DetectionMetrics, float, list[tuple[str, float]]]:
    """Evaluate 18-feature LightGBM detector with 5-fold GroupKFold by text_id."""
    extractor = TabularFeatureExtractor()
    feat_df = extractor.extract_features(df_tokens)
    detector = TabularErrorDetector()
    best_thresh, metrics, importances, _ = detector.evaluate_cv(feat_df, n_splits=n_splits)
    return metrics, best_thresh, importances


def print_table(results: list[tuple[str, DetectionMetrics]]) -> None:
    """Print Stage 1 comparison table in Markdown format."""
    fb_label = f"F{DEFAULT_DETECTION_BETA:g}"
    print("\n" + "=" * 90)
    print("STAGE 1 ERROR DETECTION RESULTS")
    print("=" * 90)
    print(
        f"| {'Method':<36} | {'Precision':<9} | {'Recall':<9} | "
        f"{'F1':<9} | {fb_label:<9} | {'Support Pos/Total':<19} |"
    )
    print("|" + "-" * 38 + "|" + "-" * 11 + "|" + "-" * 11 + "|" + "-" * 11 + "|" + "-" * 11 + "|" + "-" * 21 + "|")
    for name, m in results:
        print(m.summary_row(name))
    print("=" * 90)


def main() -> None:
    parser = argparse.ArgumentParser(description="UNICORN Stage 1 Error Detection Runner")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["hunspell", "lightgbm", "all"],
        help="Detector mode to evaluate (hunspell, lightgbm, or all).",
    )
    parser.add_argument("--max-texts", type=int, default=None, help="Optional document limit.")
    parser.add_argument(
        "--n-splits",
        type=int,
        default=DEFAULT_DETECTION_N_SPLITS,
        help=f"GroupKFold splits (default: {DEFAULT_DETECTION_N_SPLITS}).",
    )
    args = parser.parse_args()

    loader = CorcelTokenLoader()
    df = loader.load_tokens(use_cache=True, only_words=False, max_texts=args.max_texts)
    word_df = df[df["is_word"] == True].copy().reset_index(drop=True)

    results: list[tuple[str, DetectionMetrics]] = []
    if args.mode in ("hunspell", "all"):
        results.append(("Hunspell Baseline (pt_BR)", run_hunspell_baseline(word_df)))

    if args.mode in ("lightgbm", "all"):
        t0 = time.perf_counter()
        metrics, th, importances = run_lightgbm_detector(df, n_splits=args.n_splits)
        print(f"LightGBM 5-fold GroupKFold finished in {time.perf_counter() - t0:.2f}s (theta*={th:.2f})")
        print("Top 5 Features:", importances[:5])
        results.append((f"LightGBM (Group-CV th={th:.2f})", metrics))

    print_table(results)


if __name__ == "__main__":
    main()
