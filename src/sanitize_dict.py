"""
Three-step curated vocabulary construction and JamSpell language model training:
  1. Corpus filtering (Hunspell pt_BR + hyphen/enclitic validation + optional whitelist)
  2. External wordfreq lexicon filtering (top 100k PT-BR + generated valid enclitics)
  3. Homograph deflation (scaling down unaccented forms dominated >=5x in wordfreq)
"""

from collections import defaultdict
import os
from pathlib import Path
import tempfile
import unicodedata

import pandas as pd

from src.config import (
    CORPUS_FREQ_PATH,
    DATA_DIR,
    DEFAULT_DB_URL,
    HUNSPELL_AFF,
    HUNSPELL_DIC,
    MODELS_DIR,
    PT_ALPHABET,
    WHITELIST_PATH,
)

CLITICS = {
    "lo", "la", "los", "las", "no", "na", "nos", "nas",
    "lhe", "lhes", "me", "te", "se", "o", "a", "os", "as", "vos",
}


def strip_accents(s: str) -> str:
    """Strip combining accent marks from a string."""
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def load_whitelist(path: Path = WHITELIST_PATH) -> set[str]:
    """Load optional task-specific entities whitelist if present."""
    if not path.exists():
        return set()
    words: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line_clean = line.strip().lower()
        if line_clean and not line_clean.startswith("#"):
            words.add(line_clean)
    return words


def is_valid_hunspell(hs, word: str, whitelist: set[str] | None = None) -> bool:
    """Validate word or hyphenated/enclitic compound against Hunspell pt_BR."""
    w = str(word).strip().lower()
    if not w:
        return False
    if whitelist and w in whitelist:
        return True
    try:
        if hs.spell(w) or hs.spell(w.capitalize()) or hs.spell(w.upper()):
            return True
    except Exception:
        return False

    if "-" in w:
        parts = [p for p in w.split("-") if p]
        if len(parts) < 2:
            return False
        if len(parts) == 2:
            stem, clitic = parts
            if clitic in CLITICS:
                try:
                    if hs.spell(stem) or hs.spell(stem.capitalize()):
                        return True
                    for acc, inf in [("á", "ar"), ("ê", "er"), ("í", "ir"), ("ô", "or"), ("ô", "ôr")]:
                        if stem.endswith(acc):
                            cand_inf = stem[:-1] + inf
                            if hs.spell(cand_inf) or hs.spell(cand_inf.capitalize()):
                                return True
                    if hs.spell(stem + "s") or hs.spell((stem + "s").capitalize()):
                        return True
                except Exception:
                    pass
        try:
            return all(hs.spell(p) or hs.spell(p.capitalize()) for p in parts)
        except Exception:
            return False

    return False


def build_corpus_frequency_dictionary(
    output_path: Path | None = None,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Load or build raw corpus word frequency TSV from PostgreSQL tokens table."""
    target = output_path or CORPUS_FREQ_PATH
    if target.exists() and not force_rebuild:
        df_freq = pd.read_csv(target, sep="\t", keep_default_na=False)
        return df_freq[df_freq["word"].astype(str).str.len() > 0].reset_index(drop=True)

    if not DEFAULT_DB_URL:
        raise RuntimeError("DATABASE_URL must be configured to build raw corpus counts.")

    from sqlalchemy import create_engine, text

    engine = create_engine(DEFAULT_DB_URL)
    stmt = text(
        """
        SELECT LOWER(TRIM(token_text)) AS word, COUNT(*) AS freq
        FROM tokens
        WHERE is_word = true
        GROUP BY LOWER(TRIM(token_text))
        ORDER BY freq DESC, word ASC
        """
    )
    with engine.connect() as conn:
        df_freq = pd.read_sql(stmt, conn)

    df_freq = df_freq[df_freq["word"].astype(str).str.len() > 0].reset_index(drop=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    df_freq.to_csv(target, sep="\t", index=False)
    return df_freq


def build_hybrid_freq_dict(
    corpus_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    output_path: Path,
    corpus_weight: int = 10,
) -> pd.DataFrame:
    """Combine filtered corpus frequencies (10x weighted) with external PT-BR frequencies."""
    combined: dict[str, int] = {}
    for w, f in zip(ext_df["word"], ext_df["freq"]):
        combined[str(w)] = int(f)
    for w, f in zip(corpus_df["word"], corpus_df["freq"]):
        w_str = str(w)
        combined[w_str] = combined.get(w_str, 0) + int(f) * corpus_weight

    df_hyb = (
        pd.DataFrame(list(combined.items()), columns=["word", "freq"])
        .sort_values(by=["freq", "word"], ascending=[False, True])
        .reset_index(drop=True)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_hyb.to_csv(output_path, sep="\t", index=False)
    return df_hyb


def build_level1_corpus_dict(
    output_path: Path | None = None,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Step 1: Filter corpus tokens with Hunspell pt_BR, enclitics validator, and optional whitelist."""
    import hunspell

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (MODELS_DIR / "corpus_dict_level1.tsv")
    if target.exists() and not force_rebuild:
        return pd.read_csv(target, sep="\t", keep_default_na=False)

    raw_corpus_df = build_corpus_frequency_dictionary(force_rebuild=False)
    hs = hunspell.HunSpell(HUNSPELL_DIC, HUNSPELL_AFF)
    whitelist = load_whitelist()

    keep_rows = [
        (str(row.word).strip().lower(), int(row.freq))
        for row in raw_corpus_df.itertuples(index=False)
        if str(row.word).strip() and is_valid_hunspell(hs, str(row.word), whitelist=whitelist)
    ]
    df_l1 = pd.DataFrame(keep_rows, columns=["word", "freq"])
    df_l1.to_csv(target, sep="\t", index=False)
    return df_l1


def generate_valid_enclitics(base_df: pd.DataFrame, hs, min_freq: int = 5) -> pd.DataFrame:
    """Generate orthographically valid enclitic verb forms from frequent verbs."""
    infinitives = base_df[base_df["word"].str.endswith(("ar", "er", "ir")) & (base_df["freq"] >= min_freq)]
    gerunds = base_df[base_df["word"].str.endswith("ndo") & (base_df["freq"] >= min_freq)]
    conjs = base_df[
        base_df["word"].str.endswith(("a", "e", "ou", "eu", "iu", "am", "em")) & (base_df["freq"] >= 50)
    ]

    rows: list[tuple[str, int]] = []
    for _, r in infinitives.iterrows():
        w, f = str(r["word"]).strip().lower(), int(r["freq"])
        if not hs.spell(w):
            continue
        stem = w[:-2] + ("á" if w.endswith("ar") else "ê" if w.endswith("er") else "i")
        for c in ["lo", "la", "los", "las"]:
            cand = f"{stem}-{c}"
            if is_valid_hunspell(hs, cand):
                rows.append((cand, max(1, f // 10)))
        for c in ["se", "lhe", "lhes", "nos", "me"]:
            cand = f"{w}-{c}"
            if is_valid_hunspell(hs, cand):
                rows.append((cand, max(1, f // 10)))

    for _, r in gerunds.iterrows():
        w, f = str(r["word"]).strip().lower(), int(r["freq"])
        if hs.spell(w):
            for c in ["se", "lhe", "lhes", "nos", "me", "o", "a", "os", "as"]:
                cand = f"{w}-{c}"
                if is_valid_hunspell(hs, cand):
                    rows.append((cand, max(1, f // 10)))

    for _, r in conjs.iterrows():
        w, f = str(r["word"]).strip().lower(), int(r["freq"])
        if hs.spell(w):
            for c in ["se", "lhe", "lhes"]:
                cand = f"{w}-{c}"
                if is_valid_hunspell(hs, cand):
                    rows.append((cand, max(1, f // 10)))

    return pd.DataFrame(rows, columns=["word", "freq"]).drop_duplicates(subset=["word"])


def build_level2_external_dict(
    output_path: Path | None = None,
    n_words: int = 100_000,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Step 2: Filter top-N wordfreq PT-BR entries with Hunspell and generate valid enclitics."""
    import hunspell
    import wordfreq

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (MODELS_DIR / "external_pt_level2.tsv")
    if target.exists() and not force_rebuild:
        return pd.read_csv(target, sep="\t", keep_default_na=False)

    hs = hunspell.HunSpell(HUNSPELL_DIC, HUNSPELL_AFF)
    whitelist = load_whitelist()
    rows = []
    for w in wordfreq.top_n_list("pt", n_words):
        w_clean = str(w).strip().lower()
        if not w_clean or " " in w_clean or not is_valid_hunspell(hs, w_clean, whitelist=whitelist):
            continue
        freq = max(1, int(round(wordfreq.word_frequency(w_clean, "pt") * 10_000_000)))
        rows.append((w_clean, freq))

    df_l2 = pd.DataFrame(rows, columns=["word", "freq"]).drop_duplicates(subset=["word"])
    df_encl = generate_valid_enclitics(df_l2, hs, min_freq=5)
    df_l2 = (
        pd.concat([df_l2, df_encl])
        .drop_duplicates(subset=["word"])
        .sort_values(by=["freq", "word"], ascending=[False, True])
        .reset_index(drop=True)
    )
    df_l2.to_csv(target, sep="\t", index=False)
    return df_l2


def apply_level3_homograph_deflation(
    df_dict: pd.DataFrame,
    output_path: Path,
    ratio_threshold: float = 5.0,
) -> pd.DataFrame:
    """Step 3: Scale down unaccented homographs whose accented form is >=5x more frequent in wordfreq."""
    import wordfreq

    by_base: dict[str, list[tuple[str, int, float]]] = defaultdict(list)
    for w, f in zip(df_dict["word"], df_dict["freq"]):
        w_str = str(w)
        by_base[strip_accents(w_str)].append((w_str, int(f), wordfreq.word_frequency(w_str, "pt")))

    adjusted: dict[str, int] = {}
    for base, group in by_base.items():
        accented = [(w, f, p) for (w, f, p) in group if w != base]
        if len(group) == 1 or not accented:
            for w_str, f, _ in group:
                adjusted[w_str] = f
            continue

        _, best_acc_f, best_acc_p = max(accented, key=lambda x: x[2])
        for w_str, f, p in group:
            if w_str == base and best_acc_p > 0 and (best_acc_p / max(p, 1e-9)) >= ratio_threshold:
                true_ratio = p / best_acc_p
                adjusted[w_str] = max(1, min(f, int(round(best_acc_f * true_ratio))))
            else:
                adjusted[w_str] = f

    df_out = (
        pd.DataFrame(list(adjusted.items()), columns=["word", "freq"])
        .sort_values(by=["freq", "word"], ascending=[False, True])
        .reset_index(drop=True)
    )
    df_out.to_csv(output_path, sep="\t", index=False)
    return df_out


def build_sanitized_jamspell_model(
    sanitized_vocab_df: pd.DataFrame,
    force_rebuild: bool = False,
) -> Path:
    """Train JamSpell trigram model exclusively over contiguous valid curated-vocabulary spans."""
    import jamspell
    from sqlalchemy import create_engine, text
    import wordfreq

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "jamspell_sanitized_l123.bin"
    if model_path.exists() and not force_rebuild:
        return model_path

    if not DEFAULT_DB_URL:
        raise RuntimeError("DATABASE_URL must be configured to build JamSpell from corpus spans.")

    alpha_path = MODELS_DIR / "alphabet_pt.txt"
    alpha_path.write_text(PT_ALPHABET, encoding="utf-8")

    valid_words = set(sanitized_vocab_df["word"].astype(str).str.lower())
    word_to_freq = dict(zip(sanitized_vocab_df["word"].astype(str), sanitized_vocab_df["freq"].astype(int)))

    by_base: dict[str, str] = {}
    for w in valid_words:
        b = strip_accents(w)
        if w != b and (b not in by_base or word_to_freq.get(w, 0) > word_to_freq.get(by_base[b], 0)):
            by_base[b] = w

    engine = create_engine(DEFAULT_DB_URL)
    stmt = text("SELECT text_id, position, LOWER(TRIM(token_text)) AS tok, is_word FROM tokens ORDER BY text_id ASC, position ASC")
    with engine.connect() as conn:
        token_df = pd.read_sql(stmt, conn)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_txt = Path(tmpdir) / "jamspell_sanitized_corpus.txt"
        clean_spans: list[str] = []

        for _, group in token_df.groupby("text_id", sort=False):
            current_span: list[str] = []
            for tok, is_w in zip(group["tok"], group["is_word"]):
                t_str = str(tok).strip()
                if not t_str:
                    continue
                if is_w:
                    if t_str not in valid_words:
                        if len(current_span) >= 2:
                            clean_spans.append(" ".join(current_span))
                        current_span = []
                        continue
                    if t_str in by_base:
                        p_unacc = wordfreq.word_frequency(t_str, "pt")
                        p_acc = wordfreq.word_frequency(by_base[t_str], "pt")
                        if p_acc / max(p_unacc, 1e-9) >= 15.0:
                            if len(current_span) >= 2:
                                clean_spans.append(" ".join(current_span))
                            current_span = []
                            continue
                current_span.append(t_str)
            if len(current_span) >= 2:
                clean_spans.append(" ".join(current_span))

        ext_l2 = build_level2_external_dict(force_rebuild=False)
        ext_lines = [
            " ".join([str(w).strip()] * min(10, max(1, int(round(f / 500)))))
            for w, f in zip(ext_l2["word"].head(50_000), ext_l2["freq"].head(50_000))
        ]
        tmp_txt.write_text(("\n".join(clean_spans) + "\n") * 3 + "\n".join(ext_lines) + "\n", encoding="utf-8")

        jsp = jamspell.TSpellCorrector()
        jsp.TrainLangModel(str(tmp_txt), str(alpha_path), str(model_path))

    return model_path


def build_curated_pipeline_artifacts(force_rebuild: bool = True) -> None:
    """Build Levels 1-3 curated vocabularies and sanitized JamSpell binary."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    l1_corpus_df = build_level1_corpus_dict(MODELS_DIR / "corpus_dict_level1.tsv", force_rebuild=force_rebuild)
    l2_ext_df = build_level2_external_dict(MODELS_DIR / "external_pt_level2.tsv", n_words=100_000, force_rebuild=force_rebuild)
    l12_hyb_df = build_hybrid_freq_dict(l1_corpus_df, l2_ext_df, MODELS_DIR / "hybrid_pt_level12.tsv", corpus_weight=10)
    l123_hyb_df = apply_level3_homograph_deflation(l12_hyb_df, MODELS_DIR / "hybrid_pt_level123.tsv", ratio_threshold=5.0)
    build_sanitized_jamspell_model(l123_hyb_df, force_rebuild=force_rebuild)
    print(f"Curated vocabulary and JamSpell artifacts written to {MODELS_DIR}")


if __name__ == "__main__":
    build_curated_pipeline_artifacts(force_rebuild=True)
