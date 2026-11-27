"""Pytest fixtures shared across offline unit tests."""

import pandas as pd
import pytest

from tests.fixtures.data_builders import make_clean_df, make_pool_list


@pytest.fixture
def sample_clean_df() -> pd.DataFrame:
    """Provide a small, representative synthetic normalization DataFrame."""
    return make_clean_df()


@pytest.fixture
def sample_pools() -> list[list[str]]:
    """Provide synthetic candidate pools aligned with sample_clean_df."""
    return make_pool_list()


@pytest.fixture
def temp_dataset_csv(tmp_path, sample_clean_df) -> str:
    """Write a synthetic dataset CSV with an excluded admin row and return its path."""
    df_with_admin = pd.concat(
        [
            sample_clean_df,
            pd.DataFrame(
                [
                    {
                        "text_id": 999,
                        "user_id": 1,
                        "original_token": "adm",
                        "normalized_token": "admin",
                        "pre_context": "teste",
                        "post_context": "sistema",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    csv_path = tmp_path / "synthetic_corcel.csv"
    df_with_admin.to_csv(csv_path, index=False)
    return str(csv_path)
