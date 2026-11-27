"""High-level API for UNICORN orthographic normalization suggestions."""

from typing import Sequence
from src.config import DEFAULT_CONTEXT_WINDOW, DEFAULT_RETRIEVER_K, DEFAULT_TOP_K
from src.metrics import extract_context_tokens
from src.rerankers.base import BaseReranker
from src.rerankers.factory import RerankerFactory
from src.retriever import CandidateRetriever


class UnicornNormalizer:
    """
    Production-ready UNICORN normalizer combining Stage 2A retrieval and Stage 2B reranking.
    """

    def __init__(
        self,
        retriever: CandidateRetriever | None = None,
        reranker: BaseReranker | None = None,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        retriever_k: int = DEFAULT_RETRIEVER_K,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.context_window = context_window
        self.retriever_k = retriever_k

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "ensemble-bert-qwen",
        device: str = "cpu",
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        retriever_k: int = DEFAULT_RETRIEVER_K,
        enable_expansion: bool = True,
        adaptive_heuristics: bool = True,
        **kwargs,
    ) -> "UnicornNormalizer":
        """Instantiate UNICORN normalizer with pretrained transformers and curated lexicons."""
        from src.rerankers.base import HeuristicScorer

        heuristic_scorer = HeuristicScorer(adaptive=adaptive_heuristics)
        retriever = CandidateRetriever(max_k=retriever_k, enable_expansion=enable_expansion)
        reranker = RerankerFactory.create(
            identifier=model_name,
            device=device,
            heuristic_scorer=heuristic_scorer,
            **kwargs,
        )
        return cls(
            retriever=retriever,
            reranker=reranker,
            context_window=context_window,
            retriever_k=retriever_k,
        )

    def suggest(
        self,
        original_token: str,
        pre_context: str | Sequence[str] = "",
        post_context: str | Sequence[str] = "",
        top_k: int = DEFAULT_TOP_K,
    ) -> list[str]:
        """
        Return the Top-K ranked normalization suggestions for a flagged token in context.
        """
        if self.retriever is None:
            self.retriever = CandidateRetriever(max_k=self.retriever_k)
        if self.reranker is None:
            self.reranker = RerankerFactory.create("ensemble-bert-qwen")

        if isinstance(pre_context, str):
            pre_tokens = extract_context_tokens(pre_context, self.context_window, "pre")
        else:
            pre_tokens = list(pre_context)[-self.context_window :]

        if isinstance(post_context, str):
            post_tokens = extract_context_tokens(post_context, self.context_window, "post")
        else:
            post_tokens = list(post_context)[: self.context_window]

        pool = self.retriever.retrieve(
            orig=original_token,
            pre_tokens=pre_tokens,
            post_tokens=post_tokens,
            max_k=self.retriever_k,
        )
        if not pool:
            return []

        masked_text = self.reranker.format_masked_input(pre_tokens, post_tokens)
        return self.reranker.rerank_pool(
            masked_text=masked_text,
            pool=pool,
            orig=original_token,
            top_k=top_k,
        )
