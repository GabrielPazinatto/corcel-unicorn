"""Evaluation metrics and candidate suggestion post-processing utilities."""

from collections import defaultdict
from typing import Iterable, Sequence
import numpy as np
import pandas as pd


def postprocess_suggestions(
    suggestions: Iterable[str],
    original_token: str,
    max_k: int = 7,
) -> list[str]:
    """Lowercase candidates, drop duplicates and original_token, and cap at max_k."""
    orig = str(original_token).strip().lower()
    seen: set[str] = set()
    cleaned: list[str] = []
    for cand in suggestions:
        if not cand:
            continue
        c = str(cand).strip().lower()
        if not c or c == orig or c in seen:
            continue
        seen.add(c)
        cleaned.append(c)
        if len(cleaned) >= max_k:
            break
    return cleaned


def extract_context_tokens(context_str: object, window: int, side: str) -> list[str]:
    """Extract up to `window` lowercased tokens from pre_context or post_context."""
    if pd.isna(context_str) or not str(context_str).strip():
        return []
    tokens = str(context_str).strip().lower().split()
    if window <= 0:
        return []
    if side == "pre":
        return tokens[-window:]
    if side == "post":
        return tokens[:window]
    raise ValueError(f"Invalid side: {side}")


def evaluate_predictions(
    df: pd.DataFrame,
    predictions: Sequence[Sequence[str]],
    ks: Sequence[int] = (1, 3, 5, 7),
) -> dict[str, float]:
    """Compute Micro (instance-level) and Macro (type-level by original_token) Hit@k and MRR@7."""
    assert len(df) == len(predictions), (
        f"Length mismatch: df has {len(df)} rows, predictions has {len(predictions)}"
    )
    max_k = max(ks)
    total = len(df)
    hits = {k: 0 for k in ks}
    reciprocal_ranks: list[float] = []
    penalized_ranks: list[float] = []

    type_hits: dict[int, dict[str, list[float]]] = {k: defaultdict(list) for k in ks}
    type_rr: dict[str, list[float]] = defaultdict(list)
    type_prank: dict[str, list[float]] = defaultdict(list)

    gold_tokens = df["normalized_token"].astype(str).str.strip().str.lower().tolist()
    orig_tokens = df["original_token"].astype(str).str.strip().str.lower().tolist()

    for gold, orig, raw_preds in zip(gold_tokens, orig_tokens, predictions):
        preds = postprocess_suggestions(raw_preds, orig, max_k=max_k)
        if gold in preds:
            rank = preds.index(gold) + 1
            rr = 1.0 / rank
            prank = float(rank)
        else:
            rank = max_k + 1
            rr = 0.0
            prank = float(max_k + 1)

        reciprocal_ranks.append(rr)
        penalized_ranks.append(prank)
        type_rr[orig].append(rr)
        type_prank[orig].append(prank)

        for k in ks:
            hit = 1.0 if rank <= k else 0.0
            hits[k] += int(hit)
            type_hits[k][orig].append(hit)

    n_types = len(type_rr)
    metrics: dict[str, float] = {
        "n_samples": total,
        "n_unique_tokens": n_types,
    }
    for k in ks:
        metrics[f"top_{k}"] = hits[k] / total if total > 0 else 0.0
        metrics[f"hits_{k}"] = hits[k]
        metrics[f"macro_top_{k}"] = (
            float(np.mean([np.mean(vals) for vals in type_hits[k].values()]))
            if n_types > 0
            else 0.0
        )

    metrics["mrr_7"] = float(np.mean(reciprocal_ranks)) if total > 0 else 0.0
    metrics["macro_mrr_7"] = (
        float(np.mean([np.mean(vals) for vals in type_rr.values()]))
        if n_types > 0
        else 0.0
    )
    metrics["mean_rank_7"] = float(np.mean(penalized_ranks)) if total > 0 else float(max_k + 1)
    metrics["macro_mean_rank_7"] = (
        float(np.mean([np.mean(vals) for vals in type_prank.values()]))
        if n_types > 0
        else float(max_k + 1)
    )
    return metrics
