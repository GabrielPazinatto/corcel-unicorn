"""
CLI runner for UNICORN Stage 2 candidate rerankers.
Usage:
    python src/run_reranker.py --model bertimbau-base
    python src/run_reranker.py --model qwen2.5-0.5b
    python src/run_reranker.py --model ensemble-bert-qwen --expand-candidates --adaptive-heuristics
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import torch
from src.rerankers import HeuristicScorer, RerankerEvaluator, RerankerFactory


def main() -> None:
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Evaluate UNICORN Stage 2 neural rerankers.")
    parser.add_argument(
        "--model",
        type=str,
        default="ensemble-bert-qwen",
        help="Model key (bertimbau-base, qwen2.5-0.5b, ensemble-bert-qwen).",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size.")
    parser.add_argument("--weight-bert", type=float, default=0.5, help="Ensemble weight for BERTimbau.")
    parser.add_argument("--weight-qwen", type=float, default=0.5, help="Ensemble weight for Qwen 2.5.")
    parser.add_argument("--context-window", type=int, default=8, help="Context tokens on each side.")
    parser.add_argument("--sample-limit", type=int, default=None, help="Optional sample limit.")
    parser.add_argument("--rank-weight", type=float, default=3.5, help="Reciprocal retrieval rank weight.")
    parser.add_argument("--edit-weight", type=float, default=1.2, help="Levenshtein edit distance penalty.")
    parser.add_argument("--device", type=str, default=default_device, help="Device (cpu or cuda).")
    parser.add_argument("--save-predictions", type=str, default=None, help="Optional predictions CSV output path.")
    parser.add_argument("--save-scores", type=str, default=None, help="Optional candidate scores CSV output path.")
    parser.add_argument(
        "--expand-candidates",
        action="store_true",
        default=True,
        help="Enable cross-linguistic morphological expansion and OOV terms.",
    )
    parser.add_argument(
        "--adaptive-heuristics",
        action="store_true",
        default=False,
        help="Soften fixed edit-distance penalty on known L1 cognate pairs.",
    )

    args = parser.parse_args()

    heuristic_scorer = HeuristicScorer(
        rank_weight=args.rank_weight,
        edit_dist_weight=args.edit_weight,
        adaptive=args.adaptive_heuristics,
    )

    reranker = RerankerFactory.create(
        identifier=args.model,
        heuristic_scorer=heuristic_scorer,
        device=args.device,
        weight_bert=args.weight_bert,
        weight_qwen=args.weight_qwen,
    )

    evaluator = RerankerEvaluator(
        batch_size=args.batch_size,
        context_window=args.context_window,
        cache_pools=True,
    )

    evaluator.run_evaluation(
        reranker=reranker,
        sample_limit=args.sample_limit,
        save_predictions_path=args.save_predictions,
        save_scores_path=args.save_scores,
        enable_expansion=args.expand_candidates,
    )


if __name__ == "__main__":
    main()
