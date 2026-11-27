"""Unit tests for CandidateRetriever and pool caching in src/retriever.py."""

import json
import pytest

from src.retriever import CandidateRetriever, get_or_create_candidate_pools


def test_uses_valid_cache_without_initializing_jamspell(tmp_path, sample_clean_df, monkeypatch):
    cache_path = tmp_path / "valid_pools.json"
    cached_pools = [["a"], ["b"], ["c"], ["d"]]
    cache_path.write_text(json.dumps(cached_pools), encoding="utf-8")

    def fail_retrieve(*args, **kwargs):
        raise AssertionError("Should not invoke retrieve when valid cache exists")

    monkeypatch.setattr(CandidateRetriever, "retrieve", fail_retrieve)
    pools = get_or_create_candidate_pools(sample_clean_df, cache_path=cache_path, force_rebuild=False)
    assert pools == cached_pools


def test_ignores_stale_cache_with_mismatched_length(tmp_path, sample_clean_df, monkeypatch):
    cache_path = tmp_path / "stale_pools.json"
    cache_path.write_text(json.dumps([["only_one"]]), encoding="utf-8")

    calls = []

    def fake_retrieve(self, orig, pre_tokens, post_tokens, max_k=20):
        calls.append(orig)
        return [f"{orig}_fixed"]

    monkeypatch.setattr(CandidateRetriever, "retrieve", fake_retrieve)
    pools = get_or_create_candidate_pools(sample_clean_df, cache_path=cache_path, max_k=5)

    assert len(pools) == len(sample_clean_df)
    assert len(calls) == len(sample_clean_df)
    assert json.loads(cache_path.read_text(encoding="utf-8")) == pools


def test_retriever_constructor_sets_expander_only_when_enabled():
    with_exp = CandidateRetriever(enable_expansion=True)
    without_exp = CandidateRetriever(enable_expansion=False)
    assert with_exp._expander is not None
    assert without_exp._expander is None
