"""Dataset loading and validation utilities."""

from pathlib import Path
from typing import Sequence
import pandas as pd
from src.config import CORCEL_CLEAN_PATH, EXCLUDED_USER_IDS

REQUIRED_COLUMNS = [
    "original_token",
    "normalized_token",
]


def load_clean_dataset(
    path: Path | str | None = None,
    required_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Load a normalization dataset CSV and filter out excluded administrative rows.

    Parameters:
        path: Path to dataset CSV (defaults to CORCEL_CLEAN_PATH).
        required_columns: Columns required to be present in the CSV.

    Returns:
        Validated pd.DataFrame with clean consecutive indices.
    """
    target_path = Path(path) if path is not None else CORCEL_CLEAN_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {target_path}")

    df = pd.read_csv(target_path)

    cols_to_check = required_columns or REQUIRED_COLUMNS
    missing_cols = [c for c in cols_to_check if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {target_path}: {missing_cols}")

    if "user_id" in df.columns:
        admin_mask = df["user_id"].isin(EXCLUDED_USER_IDS)
        if admin_mask.any():
            df = df[~admin_mask].copy().reset_index(drop=True)

    return df
