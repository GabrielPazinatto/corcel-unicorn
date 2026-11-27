"""UNICORN Stage 2B candidate reranking modules."""

from src.rerankers.base import BaseReranker, HeuristicScorer, ScoredCandidate
from src.rerankers.causal import CausalLMReranker
from src.rerankers.ensemble import EnsembleReranker
from src.rerankers.evaluator import RerankerEvaluator
from src.rerankers.factory import MODEL_REGISTRY, RerankerFactory
from src.rerankers.log_linear import (
    CORE_LOG_LINEAR_FEATURES,
    EXTENDED_LOG_LINEAR_FEATURES,
    RANK_AUGMENTED_LOG_LINEAR_FEATURES,
    LogLinearReranker,
    enrich_candidate_features,
    evaluate_log_linear_cv,
)
from src.rerankers.mlm import MLMReranker
from src.retriever import get_or_create_candidate_pools

__all__ = [
    "BaseReranker",
    "CausalLMReranker",
    "CORE_LOG_LINEAR_FEATURES",
    "EnsembleReranker",
    "EXTENDED_LOG_LINEAR_FEATURES",
    "HeuristicScorer",
    "LogLinearReranker",
    "MLMReranker",
    "MODEL_REGISTRY",
    "RANK_AUGMENTED_LOG_LINEAR_FEATURES",
    "RerankerEvaluator",
    "RerankerFactory",
    "ScoredCandidate",
    "enrich_candidate_features",
    "evaluate_log_linear_cv",
    "get_or_create_candidate_pools",
]
