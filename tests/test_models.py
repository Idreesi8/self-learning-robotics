"""Tests for src/models.py"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data_loader, models, preprocessing


def _splits(n=300):
    return preprocessing.prepare(data_loader.generate_synthetic(n_samples=n, seed=1))


@pytest.mark.parametrize("name,factory", list(models.MODEL_REGISTRY.items()))
def test_registry_model_fit_predict(name, factory):
    splits = _splits()
    m = factory()
    m.fit(splits.X_train, splits.y_train)
    preds = m.predict(splits.X_test)
    assert len(preds) == len(splits.y_test)
    assert set(preds).issubset(set(splits.y_train))


@pytest.mark.parametrize("name,factory", list(models.MODEL_REGISTRY.items()))
def test_registry_model_accuracy_above_chance(name, factory):
    splits = _splits(500)
    m = factory()
    m.fit(splits.X_train, splits.y_train)
    acc = m.score(splits.X_test, splits.y_test)
    assert acc > 0.5, f"{name} accuracy {acc:.3f} is at or below chance"


def test_fit_online_history_length():
    splits = _splits()
    rbf = models.build_rbf_sampler()
    X_rbf = rbf.fit_transform(splits.X_train)
    online = models.build_sgd_online()
    classes = np.unique(splits.y_train)
    history = models.fit_online(online, X_rbf, splits.y_train, classes=classes, n_passes=4)
    assert len(history) == 4


def test_fit_online_early_stopping_caps_passes():
    splits = _splits()
    rbf = models.build_rbf_sampler()
    X_train_rbf = rbf.fit_transform(splits.X_train)
    X_val_rbf = rbf.transform(splits.X_val)
    online = models.build_sgd_online()
    classes = np.unique(splits.y_train)
    history = models.fit_online(
        online, X_train_rbf, splits.y_train, classes=classes,
        X_val=X_val_rbf, y_val=splits.y_val,
        n_passes=50, patience=2,
    )
    assert len(history) < 50


def test_fit_online_history_values_are_valid_accuracies():
    splits = _splits()
    rbf = models.build_rbf_sampler()
    X_rbf = rbf.fit_transform(splits.X_train)
    online = models.build_sgd_online()
    classes = np.unique(splits.y_train)
    history = models.fit_online(online, X_rbf, splits.y_train, classes=classes, n_passes=3)
    assert all(0.0 <= acc <= 1.0 for acc in history)


def test_build_rbf_sampler_output_shape():
    splits = _splits()
    rbf = models.build_rbf_sampler()
    X_out = rbf.fit_transform(splits.X_train)
    assert X_out.shape[0] == splits.X_train.shape[0]
    assert X_out.shape[1] == 300  # n_components from config
