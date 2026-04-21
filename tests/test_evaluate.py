"""Tests for src/evaluate.py"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

matplotlib.use("Agg")  # non-interactive backend for CI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data_loader, evaluate, models, preprocessing


def _fitted_model(factory, n=300):
    df = data_loader.generate_synthetic(n_samples=n, seed=2)
    splits = preprocessing.prepare(df)
    m = factory()
    m.fit(splits.X_train, splits.y_train)
    return m, splits


def test_score_model_required_keys():
    m, splits = _fitted_model(models.build_decision_tree)
    result = evaluate.score_model("DT", m, splits.X_test, splits.y_test)
    assert "accuracy" in result
    assert "macro_f1" in result
    assert "weighted_f1" in result


def test_score_model_accuracy_in_range():
    m, splits = _fitted_model(models.build_decision_tree)
    result = evaluate.score_model("DT", m, splits.X_test, splits.y_test)
    assert 0.0 <= result["accuracy"] <= 1.0
    assert 0.0 <= result["macro_f1"] <= 1.0


def test_results_table_sorted_descending_by_macro_f1():
    scores = [
        {"model": "weak",   "accuracy": 0.6, "macro_f1": 0.6, "weighted_f1": 0.6},
        {"model": "strong", "accuracy": 0.9, "macro_f1": 0.9, "weighted_f1": 0.9},
        {"model": "mid",    "accuracy": 0.75, "macro_f1": 0.75, "weighted_f1": 0.75},
    ]
    table = evaluate.results_table(scores)
    assert list(table.index) == ["strong", "mid", "weak"]


def test_plot_confusion_returns_figure():
    m, splits = _fitted_model(models.build_decision_tree)
    fig = evaluate.plot_confusion(
        m, splits.X_test, splits.y_test, splits.class_names, title="Test CM"
    )
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_confusion_saves_file(tmp_path):
    m, splits = _fitted_model(models.build_decision_tree)
    out = tmp_path / "cm.png"
    evaluate.plot_confusion(
        m, splits.X_test, splits.y_test, splits.class_names,
        title="Test CM", save_path=out,
    )
    assert out.exists() and out.stat().st_size > 0
    plt.close("all")


def test_full_classification_report_contains_classes():
    m, splits = _fitted_model(models.build_decision_tree)
    report = evaluate.full_classification_report(
        m, splits.X_test, splits.y_test, splits.class_names
    )
    for cls in splits.class_names:
        assert cls in report
