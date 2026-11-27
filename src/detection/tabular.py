"""
Stage 1 Supervised Error Detection: 18-feature extraction and LightGBM classifier.

Trains an unweighted LightGBM classifier using 5-fold GroupKFold partitioned
by document identifier (text_id) and calibrates threshold theta* to maximize F2.
"""

from collections import defaultdict
from pathlib import Path
import re
import unicodedata

try:
    import hunspell
    import jamspell
except ImportError:
    hunspell = None
    jamspell = None

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.config import (
    DEFAULT_DETECTION_BETA,
    DEFAULT_DETECTION_N_SPLITS,
    DEFAULT_HYBRID_FREQ_PATH,
    DEFAULT_HYBRID_VOCAB_PATH,
    DEFAULT_JAMSPELL_SANITIZED_PATH,
    DEFAULT_JAMSPELL_WINDOW,
    DEFAULT_LIGHTGBM_PARAMS,
    DEFAULT_RANDOM_STATE,
    HUNSPELL_AFF,
    HUNSPELL_DIC,
    SPANISH_SUFFIX_REGEX,
)
from src.detection.metrics import DetectionMetrics, find_optimal_threshold

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_LIGHTGBM = False


def strip_accents(text: str) -> str:
    """Strip Unicode combining diacritics from a string."""
    nfkd = unicodedata.normalize("NFD", text)
    return "".join(c for c in nfkd if unicodedata.category(c) != "Mn")


class TabularFeatureExtractor:
    """Extracts the 18-dimensional UNICORN Stage 1 feature vector per word token."""

    def __init__(
        self,
        hunspell_dic: str = HUNSPELL_DIC,
        hunspell_aff: str = HUNSPELL_AFF,
        hybrid_vocab_path: Path | str = DEFAULT_HYBRID_VOCAB_PATH,
        hybrid_freq_path: Path | str = DEFAULT_HYBRID_FREQ_PATH,
        jamspell_model_path: Path | str = DEFAULT_JAMSPELL_SANITIZED_PATH,
    ) -> None:
        if hunspell is None or jamspell is None:
            raise ImportError("hunspell and jamspell are required for TabularFeatureExtractor")

        self.hs = hunspell.HunSpell(str(hunspell_dic), str(hunspell_aff))

        self.hybrid_vocab: set[str] = set()
        v_path = Path(hybrid_vocab_path)
        if v_path.exists():
            with open(v_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if parts:
                        self.hybrid_vocab.add(parts[0].lower())

        self.word_freqs: dict[str, int] = {}
        self.accent_map: dict[str, list[tuple[str, int]]] = defaultdict(list)
        f_path = Path(hybrid_freq_path)
        if f_path.exists():
            with open(f_path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if idx == 0 and "freq" in line:
                        continue
                    parts = line.strip().split("\t")
                    if len(parts) == 2:
                        w, cnt = parts[0].lower(), int(parts[1])
                        self.word_freqs[w] = cnt
                        s = strip_accents(w)
                        if s != w:
                            self.accent_map[s].append((w, cnt))

            for k in self.accent_map:
                self.accent_map[k].sort(key=lambda x: x[1], reverse=True)

        self.corrector = jamspell.TSpellCorrector()
        jm_path = Path(jamspell_model_path)
        if jm_path.exists():
            self.corrector.LoadLangModel(str(jm_path))
            self.corrector.SetPenalty(0.0, 0.0)

        self.spanish_regex = re.compile(SPANISH_SUFFIX_REGEX, re.IGNORECASE)

    def extract_features(self, df_tokens: pd.DataFrame) -> pd.DataFrame:
        """Extract all 18 tabular features grouped cleanly per text_id."""
        texts_tokens = df_tokens.groupby("text_id")
        rows = []

        for text_id, group in texts_tokens:
            words = [str(t) for t in group["token_text"].values]
            is_word_list = group["is_word"].values
            targets = group["to_be_normalized"].values
            positions = group["position"].values
            n = len(words)
            max_pos = max(positions.max() if len(positions) > 0 else 1, 1)

            for i in range(n):
                if not is_word_list[i]:
                    continue

                token = words[i]
                t_low = token.lower()
                target = int(targets[i])

                w_start = max(0, i - DEFAULT_JAMSPELL_WINDOW)
                w_end = min(n, i + DEFAULT_JAMSPELL_WINDOW + 1)
                window_words = words[w_start:w_end]
                pos_in_win = i - w_start

                cands = dict(self.corrector.GetCandidatesWithScores(window_words, pos_in_win))
                s_curr = cands.get(t_low, -999.0)
                s_best = -999.0
                best_cand = ""
                if cands:
                    sorted_c = sorted(cands.items(), key=lambda x: x[1], reverse=True)
                    best_cand, s_best = sorted_c[0]

                jam_delta = (s_best - s_curr) if (s_curr > -900 and s_best > -900) else 50.0
                jam_is_top = int(best_cand.lower() == t_low)

                has_acc = int(t_low != strip_accents(t_low))
                acc_cand_ratio = 0.0
                if t_low in self.accent_map:
                    _, acc_f = self.accent_map[t_low][0]
                    curr_f = self.word_freqs.get(t_low, 0)
                    acc_cand_ratio = float(np.log1p(acc_f) - np.log1p(curr_f))

                rows.append({
                    "text_id": text_id,
                    "target": target,
                    "hs_misspelled": int(not self.hs.spell(token)),
                    "oov_hybrid": int(t_low not in self.hybrid_vocab),
                    "log_hybrid_freq": float(np.log1p(self.word_freqs.get(t_low, 0))),
                    "jam_token_score": float(max(s_curr, -300.0)),
                    "jam_top_score": float(max(s_best, -300.0)),
                    "jam_delta": float(min(jam_delta, 100.0)),
                    "jam_is_top": jam_is_top,
                    "token_len": len(token),
                    "has_accent": has_acc,
                    "is_title": int(token.istitle()),
                    "is_upper": int(token.isupper()),
                    "is_digit": int(token.isdigit()),
                    "has_hyphen": int("-" in token),
                    "has_spanish": int(bool(self.spanish_regex.search(token))),
                    "accent_ratio": acc_cand_ratio,
                    "position_ratio": float(positions[i] / max_pos),
                    "prev_is_punct": int(i > 0 and not is_word_list[i - 1]),
                    "next_is_punct": int(i < n - 1 and not is_word_list[i + 1]),
                })

        return pd.DataFrame(rows)


class TabularErrorDetector:
    """Trains and evaluates the Stage 1 LightGBM detector using GroupKFold."""

    def __init__(self, random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.random_state = random_state

    def evaluate_cv(
        self,
        df_features: pd.DataFrame,
        n_splits: int = DEFAULT_DETECTION_N_SPLITS,
        beta: float = DEFAULT_DETECTION_BETA,
    ) -> tuple[float, DetectionMetrics, list[tuple[str, float]], np.ndarray]:
        """Run GroupKFold cross-validation grouped by text_id."""
        feature_cols = [c for c in df_features.columns if c not in ("text_id", "target")]
        X = df_features[feature_cols].values
        y = df_features["target"].values
        groups = df_features["text_id"].values

        gkf = GroupKFold(n_splits=n_splits)
        oof_probs = np.zeros(len(y), dtype=float)

        lgb_params = dict(DEFAULT_LIGHTGBM_PARAMS)
        lgb_params["random_state"] = self.random_state

        for train_idx, val_idx in gkf.split(X, y, groups=groups):
            X_train, y_train = X[train_idx], y[train_idx]
            X_val = X[val_idx]

            if HAS_LIGHTGBM:
                clf = lgb.LGBMClassifier(**lgb_params)
            else:
                clf = HistGradientBoostingClassifier(
                    max_iter=lgb_params.get("n_estimators", 100),
                    learning_rate=lgb_params.get("learning_rate", 0.05),
                    random_state=self.random_state,
                    class_weight=lgb_params.get("class_weight", None),
                )

            clf.fit(X_train, y_train)
            oof_probs[val_idx] = clf.predict_proba(X_val)[:, 1]

        best_thresh, best_metrics = find_optimal_threshold(y, oof_probs, beta=beta)

        if HAS_LIGHTGBM:
            full_clf = lgb.LGBMClassifier(**lgb_params)
            full_clf.fit(X, y)
            importances = sorted(
                zip(feature_cols, [float(x) for x in full_clf.feature_importances_]),
                key=lambda x: x[1],
                reverse=True,
            )
        else:
            importances = [(c, 0.0) for c in feature_cols]

        return best_thresh, best_metrics, importances, oof_probs
