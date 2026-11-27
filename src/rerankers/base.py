"""
Base abstractions and heuristic orthographic/lexical scorer for Stage 2B rerankers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence
from rapidfuzz.distance import Levenshtein

from src.config import (
    ADAPTIVE_COGNATE_EFFECTIVE_DIST,
    DEFAULT_HEURISTIC_EDIT_DIST_WEIGHT,
    DEFAULT_HEURISTIC_RANK_DECAY,
    DEFAULT_HEURISTIC_RANK_WEIGHT,
)


@dataclass(frozen=True)
class ScoredCandidate:
    """Candidate token paired with contextual and heuristic orthographic/lexical scores."""

    term: str
    context_score: float
    heuristic_score: float
    final_score: float
    retriever_rank: int
    edit_distance: int
    bert_score: float | None = None
    qwen_score: float | None = None


class HeuristicScorer:
    """
    Computes fixed heuristic orthographic and retrieval-rank scores:
        (rank_weight / (rank ** rank_decay)) - (edit_dist_weight * distance)
    """

    def __init__(
        self,
        rank_weight: float = DEFAULT_HEURISTIC_RANK_WEIGHT,
        rank_decay: float = DEFAULT_HEURISTIC_RANK_DECAY,
        edit_dist_weight: float = DEFAULT_HEURISTIC_EDIT_DIST_WEIGHT,
        adaptive: bool = False,
    ) -> None:
        self.rank_weight = rank_weight
        self.rank_decay = rank_decay
        self.edit_dist_weight = edit_dist_weight
        self.adaptive = adaptive

    def compute(self, orig: str, cand: str, rank: int) -> float:
        dist = Levenshtein.distance(orig, cand)
        effective_dist = float(dist)
        if self.adaptive and dist >= 2:
            from src.expansion import is_known_cognate_pair
            if is_known_cognate_pair(orig, cand):
                effective_dist = ADAPTIVE_COGNATE_EFFECTIVE_DIST
        score = (self.rank_weight / (rank ** self.rank_decay)) - (
            self.edit_dist_weight * effective_dist
        )
        return float(score)


class BaseReranker(ABC):
    """Abstract interface for contextual candidate rerankers."""

    def __init__(
        self,
        model_name: str,
        heuristic_scorer: HeuristicScorer | None = None,
    ) -> None:
        self.model_name = model_name
        self.heuristic_scorer = heuristic_scorer or HeuristicScorer()

    @property
    @abstractmethod
    def mask_token(self) -> str:
        """Sentinel/mask token expected by this model family."""

    def format_masked_input(self, pre_tokens: Sequence[str], post_tokens: Sequence[str]) -> str:
        """Format masked sentence context using the model's mask/sentinel token."""
        pre_str = " ".join(pre_tokens)
        post_str = " ".join(post_tokens)
        return f"{pre_str} {self.mask_token} {post_str}".strip()

    @abstractmethod
    def score_batch(
        self,
        batch_masked_texts: list[str],
        batch_pools: list[list[str]],
        batch_origs: list[str],
    ) -> list[list[ScoredCandidate]]:
        """Score a batch of candidate pools given their masked context windows."""

    def rerank_pool(
        self,
        masked_text: str,
        pool: list[str],
        orig: str,
        top_k: int = 7,
    ) -> list[str]:
        """Rerank a single candidate pool and return the top-k candidate strings."""
        scored = self.score_batch([masked_text], [pool], [orig])[0]
        return [c.term for c in scored[:top_k]]
