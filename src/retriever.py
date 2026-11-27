"""
Stage 2A candidate retrieval combining MorphologicalExpander, JamSpell, and SymSpell.
"""

from pathlib import Path
import json
import time
from typing import Sequence
import pandas as pd

from src.config import (
    CANDIDATE_POOLS_CACHE_PATH,
    CANDIDATE_POOLS_EXPANDED_CACHE_PATH,
    DEFAULT_CURATED_VOCAB_PATH,
    DEFAULT_JAMSPELL_SANITIZED_PATH,
    DEFAULT_JAMSPELL_WINDOW,
    DEFAULT_RETRIEVER_K,
    DEFAULT_SYMSPELL_MAX_EDIT_DISTANCE,
    DEFAULT_SYMSPELL_PREFIX_LENGTH,
)
from src.metrics import extract_context_tokens, postprocess_suggestions


class CandidateRetriever:
    """
    Multi-source candidate retrieval engine fusing cross-linguistic morphological
    expansion, JamSpell contextual trigrams, and SymSpell edit-distance lookup.
    """

    def __init__(
        self,
        vocab_path: Path | str | None = None,
        jamspell_model_path: Path | str | None = None,
        max_k: int = DEFAULT_RETRIEVER_K,
        enable_expansion: bool = True,
    ) -> None:
        self.max_k = max_k
        self.enable_expansion = enable_expansion
        self.vocab_path = Path(vocab_path) if vocab_path else DEFAULT_CURATED_VOCAB_PATH
        self.jamspell_model_path = (
            Path(jamspell_model_path) if jamspell_model_path else DEFAULT_JAMSPELL_SANITIZED_PATH
        )
        self._sym = None
        self._jsp = None
        self._sym_cache: dict[str, list[str]] = {}
        self._jsp_cache: dict[tuple, list[str]] = {}
        self._expander = None
        if enable_expansion:
            from src.expansion import MorphologicalExpander
            self._expander = MorphologicalExpander()

    def _ensure_models_loaded(self) -> None:
        if self._sym is not None and self._jsp is not None:
            return

        from symspellpy import SymSpell
        import jamspell

        if not self.vocab_path.exists():
            raise FileNotFoundError(f"Curated vocabulary file not found: {self.vocab_path}")
        if not self.jamspell_model_path.exists():
            raise FileNotFoundError(f"JamSpell binary model not found: {self.jamspell_model_path}")

        vocab_df = pd.read_csv(self.vocab_path, sep="\t", keep_default_na=False)
        self._sym = SymSpell(
            max_dictionary_edit_distance=DEFAULT_SYMSPELL_MAX_EDIT_DISTANCE,
            prefix_length=DEFAULT_SYMSPELL_PREFIX_LENGTH,
        )
        for w, f in zip(vocab_df["word"], vocab_df["freq"]):
            self._sym.create_dictionary_entry(str(w), int(f))

        if self.enable_expansion:
            from src.expansion import EXPANDED_OOV_WORDS
            for w in EXPANDED_OOV_WORDS:
                self._sym.create_dictionary_entry(str(w), 1000)

        self._jsp = jamspell.TSpellCorrector()
        self._jsp.LoadLangModel(str(self.jamspell_model_path))

    def retrieve(
        self,
        orig: str,
        pre_tokens: Sequence[str],
        post_tokens: Sequence[str],
        max_k: int | None = None,
    ) -> list[str]:
        """Retrieve ranked candidate strings for a flagged token in sentence context."""
        self._ensure_models_loaded()
        from symspellpy import Verbosity

        k = max_k or self.max_k
        orig_clean = str(orig).strip().lower()

        expanded_candidates: list[str] = []
        if self._expander is not None:
            expanded_candidates = self._expander.expand(orig_clean)

        if orig_clean not in self._sym_cache:
            sugs = self._sym.lookup(orig_clean, Verbosity.ALL, max_edit_distance=2, include_unknown=False)
            self._sym_cache[orig_clean] = [s.term for s in sugs]
        sym_candidates = self._sym_cache[orig_clean]

        ctx_key = (tuple(pre_tokens), orig_clean, tuple(post_tokens))
        if ctx_key not in self._jsp_cache:
            sentence = list(pre_tokens) + [orig_clean] + list(post_tokens)
            pos = len(pre_tokens)
            self._jsp_cache[ctx_key] = list(self._jsp.GetCandidates(sentence, pos))
        jsp_candidates = self._jsp_cache[ctx_key]

        # Precedence order: MorphologicalExpander -> JamSpell -> SymSpell
        fused_raw = expanded_candidates + jsp_candidates + sym_candidates
        return postprocess_suggestions(fused_raw, orig_clean, max_k=k)


def get_or_create_candidate_pools(
    df: pd.DataFrame,
    cache_path: Path | None = None,
    max_k: int = DEFAULT_RETRIEVER_K,
    force_rebuild: bool = False,
    enable_expansion: bool = True,
) -> list[list[str]]:
    """Retrieve or compute fused Stage 2A candidate pools (K=20) with disk caching."""
    if cache_path is not None:
        cache_target = Path(cache_path)
    else:
        cache_target = (
            CANDIDATE_POOLS_EXPANDED_CACHE_PATH if enable_expansion else CANDIDATE_POOLS_CACHE_PATH
        )

    if cache_target.exists() and not force_rebuild:
        try:
            with open(cache_target, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if len(cached) == len(df):
                return cached
        except Exception:
            pass

    retriever = CandidateRetriever(max_k=max_k, enable_expansion=enable_expansion)
    print(f"Generating candidate pools (K={max_k}, expand={enable_expansion})...")
    t0 = time.perf_counter()

    pools: list[list[str]] = []
    for row in df.itertuples(index=False):
        orig = str(row.original_token).strip().lower()
        pre = extract_context_tokens(row.pre_context, DEFAULT_JAMSPELL_WINDOW, "pre")
        post = extract_context_tokens(row.post_context, DEFAULT_JAMSPELL_WINDOW, "post")
        pools.append(retriever.retrieve(orig, pre, post, max_k=max_k))

    cache_target.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_target, "w", encoding="utf-8") as f:
        json.dump(pools, f, ensure_ascii=False)
    print(f"Candidate pools cached to {cache_target} in {time.perf_counter() - t0:.1f}s")
    return pools
