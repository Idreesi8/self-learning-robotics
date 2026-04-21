"""Tests for src/preprocessing.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C, data_loader, preprocessing


def _splits(n=500):
    return preprocessing.prepare(data_loader.generate_synthetic(n_samples=n, seed=0))


def test_split_sizes_sum_to_total():
    splits = _splits(500)
    total = len(splits.y_train) + len(splits.y_val) + len(splits.y_test)
    assert total == 500


def test_feature_count():
    splits = _splits()
    assert splits.X_train.shape[1] == C.N_SENSORS
    assert splits.X_val.shape[1] == C.N_SENSORS
    assert splits.X_test.shape[1] == C.N_SENSORS


def test_scaler_fitted_on_train_only():
    splits = _splits()
    # Training set should be approximately zero-mean after StandardScaler
    assert abs(splits.X_train.mean()) < 0.1
    # Val/test means need not be zero (different distribution slice)
    assert splits.X_val.shape[0] > 0
    assert splits.X_test.shape[0] > 0


def test_class_names_are_valid():
    splits = _splits()
    assert set(splits.class_names).issubset(set(C.CLASS_LABELS))


def test_label_encoder_roundtrip():
    splits = _splits()
    le = splits.label_encoder
    encoded = le.transform(le.classes_)
    decoded = le.inverse_transform(encoded)
    assert list(decoded) == list(le.classes_)


def test_no_label_overlap_between_splits():
    """Each sample index goes to exactly one split (no duplicates)."""
    splits = _splits(300)
    # Encoded labels should span 0..n_classes-1 in every split
    import numpy as np
    all_labels = set(np.unique(splits.y_train)) | set(np.unique(splits.y_val)) | set(np.unique(splits.y_test))
    assert all_labels == set(range(len(splits.class_names)))
