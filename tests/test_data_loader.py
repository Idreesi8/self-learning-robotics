"""Basic smoke tests for the data loader."""

import sys
from pathlib import Path

# Allow running as `python tests/test_data_loader.py` from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C
from src import data_loader


def test_synthetic_shape():
    df = data_loader.generate_synthetic(n_samples=500, seed=0)
    assert len(df) == 500
    assert list(df.columns) == C.FEATURE_NAMES + ["action"]


def test_synthetic_labels_valid():
    df = data_loader.generate_synthetic(n_samples=1000, seed=0)
    assert set(df["action"].unique()).issubset(set(C.CLASS_LABELS))


def test_synthetic_ranges():
    df = data_loader.generate_synthetic(n_samples=500, seed=0)
    X = df[C.FEATURE_NAMES].to_numpy()
    assert X.min() >= 0.02 - 1e-9
    assert X.max() <= 5.0 + 1e-9


def test_load_dataset_returns_something():
    df, used_real = data_loader.load_dataset()
    assert len(df) > 0
    assert "action" in df.columns
    assert isinstance(used_real, bool)


if __name__ == "__main__":
    test_synthetic_shape()
    test_synthetic_labels_valid()
    test_synthetic_ranges()
    test_load_dataset_returns_something()
    print("All tests passed.")
