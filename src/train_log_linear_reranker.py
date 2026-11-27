"""
CLI to train and evaluate the discriminative 7-signal log-linear reranker
via GroupKFold cross-validation over cached candidate scores.

Usage:
    python src/train_log_linear_reranker.py --scores-path path/to/candidate_scores.csv.gz
"""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import json
from pathlib import Path
import pandas as pd

from src.metrics import evaluate_predictions
from src.rerankers.log_linear import (
    CORE_LOG_LINEAR_FEATURES,
    EXTENDED_LOG_LINEAR_FEATURES,
    RANK_AUGMENTED_LOG_LINEAR_FEATURES,
    enrich_candidate_features,
    evaluate_log_linear_cv,
    load_curated_vocab_freqs,
)


def _eval_fixed_column(df: pd.DataFrame, score_col: str, n_total: int, ascending: bool = False) -> dict:
    """Evaluate a baseline score or rank column on the candidate pools."""
    df_sorted = df.sort_values(
        ["instance_id", score_col, "retriever_rank"],
        ascending=[True, ascending, True],
        kind="mergesort",
    ).reset_index(drop=True)

    preds: list[list[str]] = []
    origs: list[str] = []
    golds: list[str] = []
    for _, grp in df_sorted.groupby("instance_id", sort=False):
        preds.append(grp["cand"].astype(str).tolist()[:7])
        origs.append(str(grp["orig"].iloc[0]))
        golds.append(str(grp["gold"].iloc[0]))

    df_inst = pd.DataFrame({"original_token": origs, "normalized_token": golds})
    pool_m = evaluate_predictions(df_inst, preds)
    cov = len(df_inst) / n_total
    return {
        "pool_metrics": pool_m,
        "full_top_1": pool_m["top_1"] * cov,
        "full_top_7": pool_m["top_7"] * cov,
    }


def _print_comparison_row(label: str, res: dict) -> None:
    pm = res["pool_metrics"]
    print(
        f"| {label:<38} | "
        f"{pm['top_1']*100:6.2f}% | "
        f"{pm['top_7']*100:6.2f}% | "
        f"{pm['mrr_7']*100:6.2f}% | "
        f"{pm['macro_top_1']*100:6.2f}% | "
        f"{res['full_top_1']*100:6.2f}% | "
        f"{res['full_top_7']*100:6.2f}% |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate UNICORN log-linear reranker via GroupKFold.")
    parser.add_argument(
        "--scores-path",
        type=str,
        required=True,
        help="Path to candidate-level score cache (.csv or .csv.gz).",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="GroupKFold splits grouped by text_id.")
    parser.add_argument("--l2-reg", type=float, default=1e-2, help="L2 regularization strength.")
    parser.add_argument("--vocab-path", type=str, default=None, help="Optional curated vocabulary TSV path.")
    parser.add_argument("--save-json", type=str, default=None, help="Optional JSON output summary path.")
    args = parser.parse_args()

    scores_path = Path(args.scores_path)
    if not scores_path.exists():
        raise FileNotFoundError(
            f"Candidate scores file not found: {scores_path}. "
            "Run src/run_reranker.py --model ensemble-bert-qwen --save-scores first."
        )

    print(f"Loading candidate scores from {scores_path}...")
    df_raw = pd.read_csv(scores_path, keep_default_na=False)
    if df_raw["s_bert"].isna().any() or (df_raw["s_bert"].astype(str) == "").any():
        raise ValueError("Missing s_bert values. Run src/run_reranker.py --model ensemble-bert-qwen first.")

    df_raw["s_bert"] = df_raw["s_bert"].astype(float)
    df_raw["s_qwen"] = df_raw["s_qwen"].astype(float)
    df_raw["final_score"] = df_raw["final_score"].astype(float)
    df_raw["context_score"] = df_raw["context_score"].astype(float)
    df_raw["retriever_rank"] = df_raw["retriever_rank"].astype(int)
    df_raw["edit_distance"] = df_raw["edit_distance"].astype(int)
    df_raw["is_gold"] = df_raw["is_gold"].astype(int)

    n_total = (
        int(df_raw["n_total_dataset"].iloc[0])
        if "n_total_dataset" in df_raw.columns
        else df_raw["instance_id"].nunique()
    )
    n_eval = df_raw["instance_id"].nunique()

    vocab_freqs = load_curated_vocab_freqs(args.vocab_path)
    df_feats = enrich_candidate_features(df_raw, vocab_freqs=vocab_freqs)

    print(f"\nEvaluated instances in pool: {n_eval} / {n_total} ({n_eval/n_total*100:.2f}%)")
    print(f"Total candidate rows: {len(df_feats)} | GroupKFold splits: {args.n_splits} | L2 reg: {args.l2_reg}\n")

    res_retriever = _eval_fixed_column(df_feats, "retriever_rank", n_total, ascending=True)
    res_pure_ctx = _eval_fixed_column(df_feats, "context_score", n_total, ascending=False)
    res_heuristic = _eval_fixed_column(df_feats, "final_score", n_total, ascending=False)

    res_core = evaluate_log_linear_cv(
        df_feats,
        feature_cols=CORE_LOG_LINEAR_FEATURES,
        n_splits=args.n_splits,
        l2_reg=args.l2_reg,
        n_total_dataset=n_total,
    )
    res_ext = evaluate_log_linear_cv(
        df_feats,
        feature_cols=EXTENDED_LOG_LINEAR_FEATURES,
        n_splits=args.n_splits,
        l2_reg=args.l2_reg,
        n_total_dataset=n_total,
    )
    res_rank = evaluate_log_linear_cv(
        df_feats,
        feature_cols=RANK_AUGMENTED_LOG_LINEAR_FEATURES,
        n_splits=args.n_splits,
        l2_reg=args.l2_reg,
        n_total_dataset=n_total,
    )

    print("| System / Configuration                 | Pool T1 | Pool T7 | MRR@7   | Macro T1 | Full T1 | Full T7 |")
    print("|----------------------------------------|---------|---------|---------|----------|---------|---------|")
    _print_comparison_row("Expanded Retrieval Baseline", res_retriever)
    _print_comparison_row("Ensemble (Pure Context, 0.5/0.5)", res_pure_ctx)
    _print_comparison_row("Ensemble (+ Fixed Orth./Lex. Weights)", res_heuristic)
    _print_comparison_row("Log-Linear Core (4 signals)", res_core)
    _print_comparison_row("Log-Linear Extended (6 signals)", res_ext)
    _print_comparison_row("UNICORN Rank-Augmented (7 signals)", res_rank)

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_eval": n_eval,
            "n_total": n_total,
            "n_splits": args.n_splits,
            "l2_reg": args.l2_reg,
            "models": {
                "retriever": res_retriever,
                "pure_context": res_pure_ctx,
                "fixed_heuristics": res_heuristic,
                "log_linear_core": {k: v for k, v in res_core.items() if k != "oof_preds"},
                "log_linear_extended": {k: v for k, v in res_ext.items() if k != "oof_preds"},
                "log_linear_rank": {k: v for k, v in res_rank.items() if k != "oof_preds"},
            },
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"\nSaved summary JSON to {out_path}")


if __name__ == "__main__":
    main()
