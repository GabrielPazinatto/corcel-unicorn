"""Centralized configuration, paths, and constants for UNICORN."""

from pathlib import Path
from typing import Any
import os

ROOT_DIR = Path(__file__).resolve().parent.parent

# Data, curated artifacts, and deterministic rule paths
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = DATA_DIR / "models"
RULES_DIR = DATA_DIR / "rules"

CORCEL_CLEAN_PATH = DATA_DIR / "corcel_clean.csv"
CANDIDATE_POOLS_CACHE_PATH = DATA_DIR / "candidate_pools_k20_clean.json"
CANDIDATE_POOLS_EXPANDED_CACHE_PATH = DATA_DIR / "candidate_pools_k20_expanded.json"
CORPUS_FREQ_PATH = DATA_DIR / "corpus_word_freq.tsv"
WHITELIST_PATH = ROOT_DIR / "whitelist.txt"

# Deterministic L1 transfer rules and curated lexical resources
EXPANDED_OOV_PATH = RULES_DIR / "expanded_oov_words.txt"
KNOWN_COGNATE_PAIRS_PATH = RULES_DIR / "known_cognate_pairs.tsv"
L1_TRANSFER_SHIFTS_PATH = RULES_DIR / "l1_transfer_shifts.tsv"

# Optional database connection (configured via environment variable)
DEFAULT_DB_URL = os.environ.get("DATABASE_URL", "")
EXCLUDED_USER_IDS: tuple[int, ...] = (1,)

# System Hunspell dictionary paths (pt_BR)
HUNSPELL_DIC = "/usr/share/hunspell/pt_BR.dic"
HUNSPELL_AFF = "/usr/share/hunspell/pt_BR.aff"
PT_ALPHABET = "abcdefghijklmnopqrstuvwxyzáàâãéêíóôõúüç-\n"

# Stage 1 detection paths and defaults
DETECTION_CACHE_PATH = DATA_DIR / "detection_tokens_cache.pkl.gz"
DEFAULT_HYBRID_VOCAB_PATH = MODELS_DIR / "hybrid_pt_level12.tsv"
DEFAULT_CURATED_VOCAB_PATH = MODELS_DIR / "hybrid_pt_level123.tsv"
DEFAULT_HYBRID_FREQ_PATH = MODELS_DIR / "hybrid_pt_word_freq.tsv"
DEFAULT_JAMSPELL_SANITIZED_PATH = MODELS_DIR / "jamspell_sanitized_l123.bin"

DEFAULT_RANDOM_STATE = 42
MAX_SEQUENCE_LENGTH = 128
DEFAULT_DETECTION_BETA = 2.0
DEFAULT_DETECTION_THRESHOLD = 0.15
DEFAULT_DETECTION_N_SPLITS = 5
SPANISH_SUFFIX_REGEX = r"(ción|sión|dad\b|ñ|ll|[aeiou]mente\b)"

# Stage 1 classifier hyperparameters (calibrated probabilities, class_weight=None)
DEFAULT_LIGHTGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 5,
    "num_leaves": 31,
    "class_weight": None,
    "random_state": DEFAULT_RANDOM_STATE,
    "verbose": -1,
}

DEFAULT_LOGREG_PARAMS: dict[str, Any] = {
    "max_iter": 1000,
    "class_weight": None,
    "solver": "lbfgs",
    "random_state": DEFAULT_RANDOM_STATE,
}

# Stage 2 retrieval and reranking constants
DEFAULT_JAMSPELL_WINDOW = 4
DEFAULT_CONTEXT_WINDOW = 8
DEFAULT_RETRIEVER_K = 20
DEFAULT_TOP_K = 7
DEFAULT_HEURISTIC_RANK_WEIGHT = 3.5
DEFAULT_HEURISTIC_RANK_DECAY = 0.5
DEFAULT_HEURISTIC_EDIT_DIST_WEIGHT = 1.2
ADAPTIVE_COGNATE_EFFECTIVE_DIST = 1.2
DEFAULT_SYMSPELL_MAX_EDIT_DISTANCE = 2
DEFAULT_SYMSPELL_PREFIX_LENGTH = 7


def load_expanded_oov_words() -> tuple[str, ...]:
    """Load curated valid Portuguese OOV terms with an in-memory fallback."""
    if EXPANDED_OOV_PATH.exists():
        try:
            with open(EXPANDED_OOV_PATH, "r", encoding="utf-8") as f:
                words = [line.strip().lower() for line in f if line.strip()]
                if words:
                    return tuple(words)
        except Exception:
            pass
    return (
        "acolho", "adiemos", "almoçavam", "aportações", "arredor", "assegura-se",
        "bate-papo", "belemense", "belenense", "biólogas", "causou-me", "chamam-nos",
        "comunicamo-lhes", "comunitariamente", "comêssemos", "conscientizaram-se",
        "contate-nos", "contribuirão", "cultivássemos", "custosas", "defraudem",
        "desaproveite", "desconformes", "despede-se", "destinatária", "ditavam",
        "dividiríamos", "embelezavam", "ensina-nos", "escutará", "evitaríamos",
        "familiais", "forçosa", "freados", "gravadura", "incentiva-se", "ingresse",
        "latino-americanos", "levaríamos", "locando", "mesclas", "militarizar",
        "mingar", "odontóloga", "omitível", "originará", "ornado", "outorgam",
        "permite-nos", "pontais", "presentações", "primícia", "progressam",
        "projetação", "recompô-los", "reconstituída", "reconstruí-los", "recriadas",
        "relembrança", "saúde-livre", "submerge", "submerjam", "são-carlense",
        "tornar-se-á", "transcorrida", "utilizarão", "vandalizam", "visitável",
    )


def load_known_cognate_pairs() -> frozenset[tuple[str, str]]:
    """Load known Spanish-Portuguese cognate shift pairs with fallback."""
    if KNOWN_COGNATE_PAIRS_PATH.exists():
        try:
            pairs: set[tuple[str, str]] = set()
            with open(KNOWN_COGNATE_PAIRS_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) == 2 and parts[0] != "orig":
                        pairs.add((parts[0].lower(), parts[1].lower()))
            if pairs:
                return frozenset(pairs)
        except Exception:
            pass
    return frozenset({
        ("barrio", "bairro"), ("barrios", "bairros"), ("secretos", "segredos"),
        ("paneis", "painéis"), ("paneles", "painéis"), ("paineles", "painéis"),
        ("paraiba", "parnaíba"), ("paranaiba", "parnaíba"), ("poderam", "poderão"),
        ("estam", "estão"), ("gran", "grande"), ("despido", "despeço"),
        ("movéis", "móveis"), ("queram", "queiram"), ("istos", "estes"),
    })


def load_l1_transfer_shifts() -> dict[str, str]:
    """Load deterministic Spanish-to-Portuguese lexical transfer pairs with fallback."""
    if L1_TRANSFER_SHIFTS_PATH.exists():
        try:
            shifts: dict[str, str] = {}
            with open(L1_TRANSFER_SHIFTS_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) == 2 and parts[0] != "source":
                        shifts[parts[0].lower()] = parts[1].lower()
            if shifts:
                return shifts
        except Exception:
            pass
    return {
        "pido": "peço", "nois": "nós", "es": "é", "ustedes": "vocês",
        "acá": "aqui", "asi": "assim", "interés": "interesse",
        "extranjeros": "estrangeiros", "extranjero": "estrangeiro",
        "pertenencias": "pertences", "vandalistas": "vândalos",
        "imigratinos": "imigrantes", "gram": "grande", "gran": "grande",
        "barrio": "bairro", "barrios": "bairros", "secretos": "segredos",
        "despido": "despeço", "movéis": "móveis", "ciudadanos": "cidadãos",
        "atentamente": "atenciosamente",
    }
