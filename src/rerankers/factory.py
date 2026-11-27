"""
Factory for instantiating UNICORN Stage 2B contextual rerankers.
"""

from src.rerankers.base import BaseReranker, HeuristicScorer
from src.rerankers.causal import CausalLMReranker
from src.rerankers.ensemble import EnsembleReranker
from src.rerankers.mlm import MLMReranker


MODEL_REGISTRY = {
    "bertimbau-base": ("mlm", "neuralmind/bert-base-portuguese-cased"),
    "neuralmind/bert-base-portuguese-cased": ("mlm", "neuralmind/bert-base-portuguese-cased"),
    "qwen2.5-0.5b": ("causal", "Qwen/Qwen2.5-0.5B"),
    "Qwen/Qwen2.5-0.5B": ("causal", "Qwen/Qwen2.5-0.5B"),
    "ensemble": ("ensemble", "bertimbau+qwen2.5"),
    "ensemble-bert-qwen": ("ensemble", "bertimbau+qwen2.5"),
}


class RerankerFactory:
    """Factory to resolve model identifiers and instantiate UNICORN rerankers."""

    @staticmethod
    def resolve_identifier(identifier: str) -> tuple[str, str]:
        """Resolve a model name or alias to (architecture_type, hf_model_id)."""
        key = identifier.lower().strip()
        if key in MODEL_REGISTRY:
            return MODEL_REGISTRY[key]

        if "ensemble" in key:
            return "ensemble", identifier
        if "qwen" in key:
            return "causal", identifier
        return "mlm", identifier

    @classmethod
    def create(
        cls,
        identifier: str,
        heuristic_scorer: HeuristicScorer | None = None,
        device: str = "cpu",
        **kwargs,
    ) -> BaseReranker:
        arch_type, model_hf_id = cls.resolve_identifier(identifier)

        if arch_type == "mlm":
            return MLMReranker(
                model_name=model_hf_id,
                heuristic_scorer=heuristic_scorer,
                device=device,
            )
        if arch_type == "causal":
            return CausalLMReranker(
                model_name=model_hf_id,
                heuristic_scorer=heuristic_scorer,
                device=device,
            )
        if arch_type == "ensemble":
            weight_bert = kwargs.get("weight_bert", 0.5)
            weight_qwen = kwargs.get("weight_qwen", 0.5)
            return EnsembleReranker(
                weight_bert=weight_bert,
                weight_qwen=weight_qwen,
                heuristic_scorer=heuristic_scorer,
                device=device,
            )
        raise ValueError(f"Unsupported reranker architecture: {arch_type}")
