"""Deterministic synthetic DataFrame and feature builders for offline tests."""

import numpy as np
import pandas as pd


def make_clean_df() -> pd.DataFrame:
    """Build a synthetic normalization DataFrame matching corcel_clean schema."""
    return pd.DataFrame(
        [
            {
                "text_id": 101,
                "user_id": 10,
                "original_token": "portugués",
                "normalized_token": "português",
                "pre_context": "eu gosto muito de estudar",
                "post_context": "na escola com amigos",
            },
            {
                "text_id": 102,
                "user_id": 11,
                "original_token": "tambem",
                "normalized_token": "também",
                "pre_context": "ela gosta",
                "post_context": "de ler livros antigos",
            },
            {
                "text_id": 103,
                "user_id": 12,
                "original_token": "millones",
                "normalized_token": "milhões",
                "pre_context": "existem vários",
                "post_context": "de habitantes no país",
            },
            {
                "text_id": 104,
                "user_id": 13,
                "original_token": "muinto",
                "normalized_token": "muito",
                "pre_context": "isso é",
                "post_context": "importante para todos",
            },
        ]
    )


def make_pool_list() -> list[list[str]]:
    """Build synthetic K=20 style candidate lists matching make_clean_df rows."""
    return [
        ["português", "portuguesa", "portugueses"],
        ["também", "tampouco", "tábua"],
        ["milhões", "milhão", "melhores"],
        ["muito", "muita", "muitos"],
    ]


def make_detection_tokens_df() -> pd.DataFrame:
    """Build a synthetic token stream DataFrame for Stage 1 feature extraction tests."""
    return pd.DataFrame(
        [
            {"text_id": 1, "position": 0, "token_text": "Eu", "is_word": True, "to_be_normalized": 0},
            {"text_id": 1, "position": 1, "token_text": "gosto", "is_word": True, "to_be_normalized": 0},
            {"text_id": 1, "position": 2, "token_text": "muinto", "is_word": True, "to_be_normalized": 1},
            {"text_id": 1, "position": 3, "token_text": ".", "is_word": False, "to_be_normalized": 0},
            {"text_id": 2, "position": 0, "token_text": "Fala", "is_word": True, "to_be_normalized": 0},
            {"text_id": 2, "position": 1, "token_text": "portugues", "is_word": True, "to_be_normalized": 1},
            {"text_id": 2, "position": 2, "token_text": "!", "is_word": False, "to_be_normalized": 0},
        ]
    )


def make_detection_features_df(n_texts: int = 20, tokens_per_text: int = 12) -> pd.DataFrame:
    """Build a deterministic 18-feature DataFrame for GroupKFold detector tests."""
    rng = np.random.default_rng(42)
    feature_names = [
        "hs_misspelled",
        "oov_hybrid",
        "log_hybrid_freq",
        "jam_token_score",
        "jam_top_score",
        "jam_delta",
        "jam_is_top",
        "token_len",
        "has_accent",
        "is_title",
        "is_upper",
        "is_digit",
        "has_hyphen",
        "has_spanish",
        "accent_ratio",
        "position_ratio",
        "prev_is_punct",
        "next_is_punct",
    ]
    rows = []
    for tid in range(1, n_texts + 1):
        for tok_i in range(tokens_per_text):
            target = int(tok_i % 4 == 0)
            row = {"text_id": tid, "target": target}
            for f_name in feature_names:
                val = float(rng.normal(0.0, 0.2))
                if f_name in ("hs_misspelled", "oov_hybrid"):
                    val = float(target)
                elif f_name == "jam_delta":
                    val = 10.0 if target else 0.0
                row[f_name] = val
            rows.append(row)
    return pd.DataFrame(rows)


def make_candidate_scores_df(n_instances: int = 10) -> pd.DataFrame:
    """Build synthetic candidate score rows for Stage 2B LogLinearReranker tests."""
    rows = []
    for inst in range(n_instances):
        text_id = (inst // 2) + 1
        orig = "portugués" if inst % 2 == 0 else "tambem"
        gold = "português" if inst % 2 == 0 else "também"
        distractors = ["portuguesa", "portugueses"] if inst % 2 == 0 else ["tampouco", "talvez"]
        cands = [distractors[0], gold, distractors[1]]

        for r_idx, cand in enumerate(cands, start=1):
            is_gold = int(cand == gold)
            rows.append(
                {
                    "instance_id": inst,
                    "text_id": text_id,
                    "orig": orig,
                    "gold": gold,
                    "cand": cand,
                    "is_gold": is_gold,
                    "s_bert": -0.5 if is_gold else -3.5 - 0.2 * r_idx,
                    "s_qwen": -1.2 if is_gold else -4.8 - 0.3 * r_idx,
                    "retriever_rank": 1 if is_gold else r_idx + 1,
                    "edit_distance": 1 if is_gold else 3,
                }
            )
    return pd.DataFrame(rows)
