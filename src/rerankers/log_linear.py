"""
Discriminative log-linear reranker for Stage 2B trained via GroupKFold.

Models candidate posterior probabilities over pool C_i via a conditional softmax:
    P(c | w_i, C; w) = exp(w^T phi(w_i, c, C)) / sum_{c' in C_i} exp(w^T phi(w_i, c', C))

Optimizes L2-regularized listwise cross-entropy over candidate pools via L-BFGS-B
with GroupKFold grouped by text_id to prevent cross-document leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import unicodedata

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from src.config import DEFAULT_CURATED_VOCAB_PATH
from src.expansion import EXPANDED_OOV_WORDS, MorphologicalExpander
from src.metrics import evaluate_predictions


CORE_LOG_LINEAR_FEATURES: tuple[str, ...] = (
    "s_bert",
    "s_qwen",
    "neg_edit_dist",
    "log_vocab_freq",
)

EXTENDED_LOG_LINEAR_FEATURES: tuple[str, ...] = (
    "s_bert",
    "s_qwen",
    "neg_edit_dist",
    "log_vocab_freq",
    "from_expander",
    "is_accent_only",
)

RANK_AUGMENTED_LOG_LINEAR_FEATURES: tuple[str, ...] = EXTENDED_LOG_LINEAR_FEATURES + (
    "inv_sqrt_rank",
)


def _strip_accents(text: str) -> str:
    """Return lowercase ASCII-folded form for diacritic comparison."""
    nfd = unicodedata.normalize("NFD", str(text).strip().lower())
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def load_curated_vocab_freqs(vocab_path: Path | str | None = None) -> dict[str, int]:
    """Load word -> frequency mapping from the curated Portuguese vocabulary TSV."""
    target = Path(vocab_path) if vocab_path is not None else DEFAULT_CURATED_VOCAB_PATH
    if not target.exists():
        return {}
    df_vocab = pd.read_csv(target, sep="\t", keep_default_na=False)
    return {str(w): int(f) for w, f in zip(df_vocab["word"], df_vocab["freq"])}


def enrich_candidate_features(
    df_scores: pd.DataFrame,
    vocab_freqs: dict[str, int] | None = None,
) -> pd.DataFrame:
    """
    Compute contextual, orthographic, and lexical reranking features per candidate row.

    Expected input columns:
        instance_id, text_id, orig, gold, cand, is_gold,
        s_bert, s_qwen, retriever_rank, edit_distance
    """
    df = df_scores.copy()
    if vocab_freqs is None:
        vocab_freqs = load_curated_vocab_freqs()

    expander = MorphologicalExpander()
    oov_set = set(EXPANDED_OOV_WORDS)
    expansion_cache: dict[str, set[str]] = {}

    neg_dists = np.empty(len(df), dtype=float)
    log_freqs = np.empty(len(df), dtype=float)
    inv_sqrt_ranks = np.empty(len(df), dtype=float)
    from_expander = np.empty(len(df), dtype=float)
    is_accent_only = np.empty(len(df), dtype=float)

    for idx, row in enumerate(df.itertuples(index=False)):
        orig = str(row.orig).strip().lower()
        cand = str(row.cand).strip().lower()
        dist = getattr(row, "edit_distance", None)
        if dist is None or pd.isna(dist):
            dist = Levenshtein.distance(orig, cand)
        neg_dists[idx] = -float(dist)

        freq = vocab_freqs.get(cand, 0)
        if freq == 0 and cand in oov_set:
            freq = 1000
        log_freqs[idx] = float(np.log1p(max(freq, 0)))

        rank = max(int(row.retriever_rank), 1)
        inv_sqrt_ranks[idx] = float(1.0 / np.sqrt(rank))

        if orig not in expansion_cache:
            expansion_cache[orig] = set(expander.expand(orig))
        from_expander[idx] = 1.0 if cand in expansion_cache[orig] else 0.0
        is_accent_only[idx] = (
            1.0 if (orig != cand and _strip_accents(orig) == _strip_accents(cand)) else 0.0
        )

    df["neg_edit_dist"] = neg_dists
    df["log_vocab_freq"] = log_freqs
    df["inv_sqrt_rank"] = inv_sqrt_ranks
    df["from_expander"] = from_expander
    df["is_accent_only"] = is_accent_only
    return df


@dataclass
class _GroupedPools:
    """Contiguous slice representation of candidate pools grouped by instance_id."""

    instance_ids: np.ndarray
    text_ids: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    gold_offsets: np.ndarray
    X: np.ndarray


def _build_grouped_pools(df: pd.DataFrame, feature_cols: Sequence[str]) -> _GroupedPools:
    """Sort rows by instance_id and precompute contiguous candidate pool slices."""
    df_sorted = df.sort_values(["instance_id", "retriever_rank"], kind="mergesort").reset_index(drop=True)
    inst_ids_all = df_sorted["instance_id"].to_numpy()
    _, first_idx, counts = np.unique(inst_ids_all, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    starts = first_idx[order]
    counts = counts[order]
    ends = starts + counts
    instance_ids = inst_ids_all[starts]
    text_ids = df_sorted["text_id"].to_numpy()[starts]

    is_gold = df_sorted["is_gold"].to_numpy(dtype=int)
    gold_offsets = np.empty(len(starts), dtype=int)
    for g_idx, (s, e) in enumerate(zip(starts, ends)):
        matches = np.flatnonzero(is_gold[s:e] == 1)
        if len(matches) == 0:
            raise ValueError(f"Instance {instance_ids[g_idx]} has no gold candidate in pool.")
        gold_offsets[g_idx] = int(matches[0])

    X = df_sorted[list(feature_cols)].to_numpy(dtype=float)
    return _GroupedPools(
        instance_ids=instance_ids,
        text_ids=text_ids,
        starts=starts,
        ends=ends,
        gold_offsets=gold_offsets,
        X=X,
    )


class LogLinearReranker:
    """
    Discriminative conditional log-linear reranker fitted via L-BFGS-B.
    Minimizes L2-regularized listwise cross-entropy loss across candidate pools.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] = RANK_AUGMENTED_LOG_LINEAR_FEATURES,
        l2_reg: float = 1e-2,
        sentinel_threshold: float = -100.0,
    ) -> None:
        self.feature_cols = tuple(feature_cols)
        self.l2_reg = float(l2_reg)
        self.sentinel_threshold = float(sentinel_threshold)
        self.weights_: np.ndarray | None = None
        self.feature_scales_: np.ndarray | None = None
        self.weights_standardized_: np.ndarray | None = None
        self._sentinel_fill_values: dict[int, float] = {}

    def _sanitize_sentinel_matrix(self, X: np.ndarray, fit_mode: bool = False) -> np.ndarray:
        """Replace -999.0 score-failure sentinels using training-fold medians."""
        X_clean = np.asarray(X, dtype=float).copy()
        for col_idx, col_name in enumerate(self.feature_cols):
            if col_name not in ("s_bert", "s_qwen"):
                continue
            vals = X_clean[:, col_idx]
            bad_mask = vals <= self.sentinel_threshold
            if fit_mode:
                valid = vals[~bad_mask]
                fill_val = float(np.median(valid)) if len(valid) > 0 else 0.0
                self._sentinel_fill_values[col_idx] = fill_val
            else:
                fill_val = self._sentinel_fill_values.get(col_idx, 0.0)
            if np.any(bad_mask):
                X_clean[bad_mask, col_idx] = fill_val
        return X_clean

    def fit(
        self,
        X: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        gold_offsets: np.ndarray,
    ) -> "LogLinearReranker":
        """Fit conditional softmax weights given pre-grouped candidate rows."""
        X_clean = self._sanitize_sentinel_matrix(X, fit_mode=True)
        scales = np.std(X_clean, axis=0)
        scales = np.where(scales < 1e-8, 1.0, scales)
        X_scaled = X_clean / scales

        n_groups = len(starts)
        n_features = X_clean.shape[1]
        counts = ends - starts
        group_ids = np.repeat(np.arange(n_groups), counts)
        gold_row_indices = starts + gold_offsets
        phi_gold_sum = X_scaled[gold_row_indices].sum(axis=0)
        inv_n = 1.0 / max(n_groups, 1)

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            scores = X_scaled @ w
            max_g = np.maximum.reduceat(scores, starts)
            exp_s = np.exp(scores - max_g[group_ids])
            sum_exp_g = np.add.reduceat(exp_s, starts)
            lse_g = max_g + np.log(sum_exp_g)
            total_nll = float(np.sum(lse_g - scores[gold_row_indices]))

            probs = exp_s / sum_exp_g[group_ids]
            grad_data = (probs @ X_scaled) - phi_gold_sum

            reg_loss = 0.5 * self.l2_reg * float(np.dot(w, w))
            loss = total_nll * inv_n + reg_loss
            grad = grad_data * inv_n + self.l2_reg * w
            return loss, grad

        res = minimize(
            loss_and_grad,
            x0=np.zeros(n_features, dtype=float),
            jac=True,
            method="L-BFGS-B",
        )
        self.weights_standardized_ = res.x.copy()
        self.feature_scales_ = scales
        self.weights_ = res.x / scales
        return self

    def score_features(self, X: np.ndarray) -> np.ndarray:
        """Compute linear candidate scores w^T phi in raw feature space."""
        if self.weights_ is None:
            raise RuntimeError("LogLinearReranker must be fitted before scoring.")
        X_clean = self._sanitize_sentinel_matrix(np.asarray(X, dtype=float), fit_mode=False)
        return X_clean @ self.weights_


def evaluate_log_linear_cv(
    df_features: pd.DataFrame,
    feature_cols: Sequence[str] = RANK_AUGMENTED_LOG_LINEAR_FEATURES,
    n_splits: int = 5,
    l2_reg: float = 1e-2,
    n_total_dataset: int | None = None,
) -> dict:
    """Evaluate the discriminative log-linear reranker using 5-fold GroupKFold by text_id."""
    df_sorted = df_features.sort_values(["instance_id", "retriever_rank"], kind="mergesort").reset_index(drop=True)
    grouped = _build_grouped_pools(df_sorted, feature_cols)
    n_inst = len(grouped.instance_ids)

    gkf = GroupKFold(n_splits=n_splits)
    oof_scores = np.zeros(len(df_sorted), dtype=float)
    raw_weights_folds: list[np.ndarray] = []
    std_weights_folds: list[np.ndarray] = []

    dummy_inst = np.arange(n_inst)
    for train_g_idx, val_g_idx in gkf.split(dummy_inst, groups=grouped.text_ids):
        train_row_indices = np.concatenate([np.arange(grouped.starts[g], grouped.ends[g]) for g in train_g_idx])
        X_train = grouped.X[train_row_indices]
        train_counts = grouped.ends[train_g_idx] - grouped.starts[train_g_idx]
        train_ends = np.cumsum(train_counts)
        train_starts = np.concatenate(([0], train_ends[:-1]))
        train_gold = grouped.gold_offsets[train_g_idx]

        model = LogLinearReranker(feature_cols=feature_cols, l2_reg=l2_reg)
        model.fit(X_train, train_starts, train_ends, train_gold)
        raw_weights_folds.append(model.weights_.copy())
        std_weights_folds.append(model.weights_standardized_.copy())

        val_row_indices = np.concatenate([np.arange(grouped.starts[g], grouped.ends[g]) for g in val_g_idx])
        oof_scores[val_row_indices] = model.score_features(grouped.X[val_row_indices])

    cands_all = df_sorted["cand"].astype(str).tolist()
    orig_per_inst = df_sorted["orig"].astype(str).to_numpy()[grouped.starts]
    gold_per_inst = df_sorted["gold"].astype(str).to_numpy()[grouped.starts]

    oof_preds: list[list[str]] = []
    for s, e in zip(grouped.starts, grouped.ends):
        g_scores = oof_scores[s:e]
        order = np.argsort(-g_scores, kind="mergesort")
        oof_preds.append([cands_all[s + int(idx)] for idx in order[:7]])

    df_eval_inst = pd.DataFrame({
        "original_token": orig_per_inst,
        "normalized_token": gold_per_inst,
    })
    pool_metrics = evaluate_predictions(df_eval_inst, oof_preds)

    coverage = (n_inst / n_total_dataset) if n_total_dataset else 1.0
    full_top1 = pool_metrics["top_1"] * coverage
    full_top7 = pool_metrics["top_7"] * coverage

    raw_mat = np.vstack(raw_weights_folds)
    std_mat = np.vstack(std_weights_folds)

    return {
        "feature_cols": list(feature_cols),
        "n_eval": n_inst,
        "n_total": n_total_dataset or n_inst,
        "pool_metrics": pool_metrics,
        "full_top_1": float(full_top1),
        "full_top_7": float(full_top7),
        "weights_raw_mean": {col: float(m) for col, m in zip(feature_cols, raw_mat.mean(axis=0))},
        "weights_raw_std": {col: float(s) for col, s in zip(feature_cols, raw_mat.std(axis=0))},
        "weights_std_mean": {col: float(m) for col, m in zip(feature_cols, std_mat.mean(axis=0))},
        "oof_preds": oof_preds,
    }
