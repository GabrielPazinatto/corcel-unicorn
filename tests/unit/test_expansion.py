"""Unit tests for src/expansion.py."""

from src.expansion import (
    EXPANDED_OOV_WORDS,
    KNOWN_COGNATE_PAIRS,
    MorphologicalExpander,
    is_known_cognate_pair,
)


def test_expanded_oov_words_and_cognate_pairs_loaded():
    assert len(EXPANDED_OOV_WORDS) >= 60
    assert len(KNOWN_COGNATE_PAIRS) > 0
    sample_orig, sample_cand = next(iter(KNOWN_COGNATE_PAIRS))
    assert is_known_cognate_pair(sample_orig.upper(), f" {sample_cand} ")


def test_morphological_expander_nominal_and_derivational_rules():
    expander = MorphologicalExpander()
    assert "painéis" in expander.expand("paneles")
    assert "milhões" in expander.expand("millones")
    assert "camiões" in expander.expand("camiones")
    assert "mãos" in expander.expand("manos")
    assert "importância" in expander.expand("importança")
    assert "felicidade" in expander.expand("felicidad")
    assert "segurança" in expander.expand("seguridade")
    assert "estão" in expander.expand("estam")
    assert "wikiversidade" in expander.expand("wiki")


def test_morphological_expander_uses_l1_transfer_shifts():
    expander = MorphologicalExpander()
    key, expected = next(iter(expander._lex_map.items()))
    assert expected in expander.expand(key)
