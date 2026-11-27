"""Unit tests for src/dataset.py."""

import pytest
from src.dataset import REQUIRED_COLUMNS, load_clean_dataset


def test_load_clean_dataset_filters_excluded_user_ids(temp_dataset_csv):
    df = load_clean_dataset(temp_dataset_csv)
    assert len(df) == 4
    assert 1 not in df["user_id"].tolist()
    assert list(df.index) == [0, 1, 2, 3]


def test_load_clean_dataset_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_clean_dataset(tmp_path / "missing.csv")


def test_load_clean_dataset_missing_columns_raises(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("text_id,foo\n1,bar\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required columns"):
        load_clean_dataset(bad_csv, required_columns=REQUIRED_COLUMNS)
