"""Unit tests for src/config.py constants and deterministic rule loaders."""

from pathlib import Path
from src import config


def test_rule_paths_exist():
    assert config.RULES_DIR.exists()
    assert config.EXPANDED_OOV_PATH.exists()
    assert config.KNOWN_COGNATE_PAIRS_PATH.exists()
    assert config.L1_TRANSFER_SHIFTS_PATH.exists()


def test_load_expanded_oov_words():
    words = config.load_expanded_oov_words()
    assert isinstance(words, tuple)
    assert len(words) >= 60
    assert all(isinstance(w, str) and w == w.strip().lower() for w in words)


def test_load_known_cognate_pairs():
    pairs = config.load_known_cognate_pairs()
    assert isinstance(pairs, frozenset)
    assert len(pairs) > 0
    assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in pairs)


def test_load_l1_transfer_shifts():
    shifts = config.load_l1_transfer_shifts()
    assert isinstance(shifts, dict)
    assert len(shifts) > 0
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in shifts.items())


def test_load_rule_helpers_missing_files_fallback(tmp_path: Path, monkeypatch):
    missing = tmp_path / "does_not_exist.tsv"
    monkeypatch.setattr(config, "EXPANDED_OOV_PATH", missing)
    monkeypatch.setattr(config, "KNOWN_COGNATE_PAIRS_PATH", missing)
    monkeypatch.setattr(config, "L1_TRANSFER_SHIFTS_PATH", missing)
    assert len(config.load_expanded_oov_words()) > 0
    assert len(config.load_known_cognate_pairs()) > 0
    assert len(config.load_l1_transfer_shifts()) > 0


def test_default_hyperparameters_match_paper():
    assert config.DEFAULT_DETECTION_BETA == 2.0
    assert config.DEFAULT_DETECTION_THRESHOLD == 0.15
    assert config.DEFAULT_DETECTION_N_SPLITS == 5
    assert config.DEFAULT_CONTEXT_WINDOW == 8
    assert config.DEFAULT_JAMSPELL_WINDOW == 4
    assert config.ADAPTIVE_COGNATE_EFFECTIVE_DIST == 1.2
    assert 1 in config.EXCLUDED_USER_IDS
