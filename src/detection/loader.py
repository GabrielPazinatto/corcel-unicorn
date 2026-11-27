"""
Token dataset loader for Stage 1 error detection experiments.

Extracts word tokens and aligns token-level binary labels against a clean
normalization ground-truth CSV, without printing raw student texts.
"""

from pathlib import Path
from typing import Sequence
import pandas as pd

from src.config import (
    CORCEL_CLEAN_PATH,
    DEFAULT_DB_URL,
    DETECTION_CACHE_PATH,
    EXCLUDED_USER_IDS,
)


class CorcelTokenLoader:
    """Loads and organizes document tokens for Stage 1 error detection."""

    def __init__(
        self,
        db_url: str = DEFAULT_DB_URL,
        clean_csv_path: Path | str = CORCEL_CLEAN_PATH,
        cache_path: Path | str = DETECTION_CACHE_PATH,
    ) -> None:
        self.db_url = db_url.replace("postgresql+psycopg2://", "postgresql://")
        self.clean_csv_path = Path(clean_csv_path)
        self.cache_path = Path(cache_path)
        self._annotated_text_ids: list[int] | None = None

    def get_annotated_text_ids(self) -> list[int]:
        """Return sorted unique text_ids present in the clean normalization CSV."""
        if self._annotated_text_ids is None:
            if not self.clean_csv_path.exists():
                raise FileNotFoundError(f"Clean dataset not found: {self.clean_csv_path}")
            df_clean = pd.read_csv(self.clean_csv_path)
            if "user_id" in df_clean.columns:
                df_clean = df_clean[~df_clean["user_id"].isin(EXCLUDED_USER_IDS)]
            self._annotated_text_ids = sorted([int(x) for x in df_clean["text_id"].unique()])
        return self._annotated_text_ids

    def load_tokens(
        self,
        use_cache: bool = True,
        only_words: bool = True,
        max_texts: int | None = None,
    ) -> pd.DataFrame:
        """Load token sequences from cache or database and filter word tokens."""
        if use_cache and self.cache_path.exists():
            df = pd.read_pickle(self.cache_path)
        else:
            text_ids = self.get_annotated_text_ids()
            df = self._query_database(text_ids)
            if use_cache:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_pickle(self.cache_path, compression="gzip")

        if max_texts is not None:
            chosen_texts = set(sorted(df["text_id"].unique())[:max_texts])
            df = df[df["text_id"].isin(chosen_texts)].copy().reset_index(drop=True)

        if only_words:
            df = df[df["is_word"] == True].copy().reset_index(drop=True)

        return df

    def _query_database(self, text_ids: Sequence[int]) -> pd.DataFrame:
        """Fetch tokens for text_ids from PostgreSQL and align labels with clean CSV."""
        if not self.db_url:
            raise RuntimeError(
                "DATABASE_URL is not set. Configure DATABASE_URL or provide a prebuilt cache."
            )

        import psycopg2

        conn = psycopg2.connect(self.db_url)
        try:
            query = """
                SELECT
                    id AS token_id,
                    text_id,
                    position,
                    token_text,
                    is_word,
                    COALESCE(whitespace_after, '') AS whitespace_after
                FROM tokens
                WHERE text_id = ANY(%s)
                ORDER BY text_id, position
            """
            cur = conn.cursor()
            cur.execute(query, (list(text_ids),))
            rows = cur.fetchall()
            columns = [
                "token_id",
                "text_id",
                "position",
                "token_text",
                "is_word",
                "whitespace_after",
            ]
            df = pd.DataFrame(rows, columns=columns)
            df["token_id"] = df["token_id"].astype(int)
            df["text_id"] = df["text_id"].astype(int)
            df["position"] = df["position"].astype(int)
            df["token_text"] = df["token_text"].astype(str)
            df["is_word"] = df["is_word"].astype(bool)
            df["whitespace_after"] = df["whitespace_after"].astype(str)

            df_clean = pd.read_csv(self.clean_csv_path)
            if "user_id" in df_clean.columns:
                df_clean = df_clean[~df_clean["user_id"].isin(EXCLUDED_USER_IDS)]
            clean_norm_set = set(zip(df_clean["text_id"], df_clean["start_index"]))
            df["to_be_normalized"] = [
                pair in clean_norm_set for pair in zip(df["text_id"], df["position"])
            ]
            return df
        finally:
            conn.close()
