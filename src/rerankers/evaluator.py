"""
Standardized evaluation harness for Stage 2 candidate reranking.
"""

from pathlib import Path
import time
import pandas as pd

from src.config import (
    CANDIDATE_POOLS_CACHE_PATH,
    CANDIDATE_POOLS_EXPANDED_CACHE_PATH,
    DEFAULT_CONTEXT_WINDOW,
)
from src.dataset import load_clean_dataset
from src.metrics import evaluate_predictions, extract_context_tokens
from src.rerankers.base import BaseReranker
from src.retriever import get_or_create_candidate_pools


class RerankerEvaluator:
    """Evaluation runner for Stage 2 retrieval and neural reranking strategies."""

    def __init__(
        self,
        batch_size: int = 32,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        cache_pools: bool = True,
    ) -> None:
        self.batch_size = batch_size
        self.context_window = context_window
        self.cache_pools = cache_pools

    def run_evaluation(
        self,
        reranker: BaseReranker,
        sample_limit: int | None = None,
        log_interval_batches: int = 25,
        dataset_path: Path | str | None = None,
        cache_path: Path | str | None = None,
        save_predictions_path: Path | str | None = None,
        save_scores_path: Path | str | None = None,
        enable_expansion: bool = True,
    ) -> dict:
        df = load_clean_dataset(path=dataset_path).copy()
        n_total = len(df)

        if cache_path is not None:
            pool_cache = Path(cache_path)
        else:
            pool_cache = (
                CANDIDATE_POOLS_EXPANDED_CACHE_PATH
                if enable_expansion
                else CANDIDATE_POOLS_CACHE_PATH
            )

        df["pool_20"] = get_or_create_candidate_pools(
            df,
            cache_path=pool_cache,
            force_rebuild=not self.cache_pools,
            enable_expansion=enable_expansion,
        )
        df["gold"] = df["normalized_token"].astype(str).str.strip().str.lower()
        df["orig"] = df["original_token"].astype(str).str.strip().str.lower()
        df["in_pool"] = [g in p for g, p in zip(df["gold"], df["pool_20"])]

        df_eval = df[df["in_pool"]].copy().reset_index(drop=True)
        if sample_limit is not None:
            df_eval = df_eval.head(sample_limit).copy().reset_index(drop=True)

        n_eval = len(df_eval)
        print("\n" + "=" * 90)
        print(f"RERANKING EVALUATION: {reranker.model_name}")
        print(f"Target in K-pool subset: {n_eval} / {n_total} ({n_eval/n_total*100:.2f}%)")
        print("=" * 90 + "\n")

        retriever_preds = [p[:7] for p in df_eval["pool_20"]]
        res_baseline = evaluate_predictions(df_eval, retriever_preds)

        masked_texts = []
        for row in df_eval.itertuples(index=False):
            pre_tokens = extract_context_tokens(row.pre_context, self.context_window, "pre")
            post_tokens = extract_context_tokens(row.post_context, self.context_window, "post")
            masked_texts.append(reranker.format_masked_input(pre_tokens, post_tokens))

        print(f"Running batched inference for {n_eval} sentences (batch_size={self.batch_size})...", flush=True)
        t0_inf = time.perf_counter()
        total_batches = (n_eval + self.batch_size - 1) // self.batch_size
        all_scored_candidates = []

        for b_num, i in enumerate(range(0, n_eval, self.batch_size), start=1):
            b_texts = masked_texts[i : i + self.batch_size]
            b_pools = df_eval["pool_20"].iloc[i : i + self.batch_size].tolist()
            b_origs = df_eval["orig"].iloc[i : i + self.batch_size].tolist()

            batch_scored = reranker.score_batch(b_texts, b_pools, b_origs)
            all_scored_candidates.extend(batch_scored)

            if b_num % log_interval_batches == 0 or b_num == total_batches:
                elapsed = time.perf_counter() - t0_inf
                done = min(i + self.batch_size, n_eval)
                speed = done / max(elapsed, 1e-6)
                pct = (done / n_eval) * 100
                print(
                    f"  Progress: [{done:>5d}/{n_eval}] ({pct:5.1f}%) | "
                    f"Throughput: {speed:5.1f} sent/s",
                    flush=True,
                )

        inf_time = time.perf_counter() - t0_inf
        ms_per_sent = (inf_time / max(n_eval, 1)) * 1000
        print(f"\nInference completed in {inf_time:.1f}s ({ms_per_sent:.2f} ms/sentence)")

        pure_preds = []
        hybrid_preds = []
        for scored_list in all_scored_candidates:
            pure_sorted = sorted(scored_list, key=lambda c: c.context_score, reverse=True)
            pure_preds.append([c.term for c in pure_sorted[:7]])
            hybrid_sorted = sorted(scored_list, key=lambda c: c.final_score, reverse=True)
            hybrid_preds.append([c.term for c in hybrid_sorted[:7]])

        res_pure = evaluate_predictions(df_eval, pure_preds)
        res_hybrid = evaluate_predictions(df_eval, hybrid_preds)

        if save_predictions_path is not None:
            save_path = Path(save_predictions_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            export_df = df_eval.copy()
            export_df["retriever_top7"] = [";".join(p[:7]) for p in df_eval["pool_20"]]
            export_df["retriever_top1"] = [p[0] if p else "" for p in df_eval["pool_20"]]
            export_df["pure_top7"] = [";".join(p[:7]) for p in pure_preds]
            export_df["pure_top1"] = [p[0] if p else "" for p in pure_preds]
            export_df["hybrid_top7"] = [";".join(p[:7]) for p in hybrid_preds]
            export_df["hybrid_top1"] = [p[0] if p else "" for p in hybrid_preds]
            export_df.to_csv(save_path, index=False)

        if save_scores_path is not None:
            score_path = Path(save_scores_path)
            score_path.parent.mkdir(parents=True, exist_ok=True)
            text_ids = df_eval["text_id"].tolist() if "text_id" in df_eval.columns else list(range(n_eval))
            origs = df_eval["orig"].tolist()
            golds = df_eval["gold"].tolist()

            score_rows = []
            for inst_idx, (tid, orig, gold, scored_list) in enumerate(
                zip(text_ids, origs, golds, all_scored_candidates)
            ):
                for c in scored_list:
                    score_rows.append({
                        "instance_id": inst_idx,
                        "text_id": tid,
                        "orig": orig,
                        "gold": gold,
                        "cand": c.term,
                        "is_gold": int(c.term == gold),
                        "s_bert": c.bert_score,
                        "s_qwen": c.qwen_score,
                        "context_score": c.context_score,
                        "heuristic_score": c.heuristic_score,
                        "final_score": c.final_score,
                        "retriever_rank": c.retriever_rank,
                        "edit_distance": c.edit_distance,
                        "n_total_dataset": n_total,
                    })
            pd.DataFrame(score_rows).to_csv(score_path, index=False)

        self._print_results_table(reranker.model_name, n_eval, n_total, res_baseline, res_pure, res_hybrid)
        return {
            "model_name": reranker.model_name,
            "n_eval": n_eval,
            "n_total": n_total,
            "res_baseline": res_baseline,
            "res_pure": res_pure,
            "res_hybrid": res_hybrid,
            "ms_per_sent": ms_per_sent,
        }

    def _print_results_table(
        self,
        model_name: str,
        n_eval: int,
        n_total: int,
        res_baseline: dict,
        res_pure: dict,
        res_hybrid: dict,
    ) -> None:
        print("\n" + "=" * 90)
        print(f"RERANKING RESULTS: {model_name} (N = {n_eval})")
        print("=" * 90)
        for label, res in [
            ("Retrieval Baseline", res_baseline),
            ("Pure Context", res_pure),
            ("Context + Fixed Heuristics", res_hybrid),
        ]:
            print(
                f"{label:<28} | Top-1: {res['top_1']*100:5.2f}% | "
                f"Top-7: {res['top_7']*100:5.2f}% | MRR@7: {res['mrr_7']*100:5.2f}% | "
                f"Macro Top-1: {res['macro_top_1']*100:5.2f}%"
            )
        scale = n_eval / max(n_total, 1)
        print(
            f"\nFull-dataset projection (N={n_total}): "
            f"Top-1={res_hybrid['top_1']*scale*100:.2f}% | "
            f"Top-7={res_hybrid['top_7']*scale*100:.2f}%\n"
        )
