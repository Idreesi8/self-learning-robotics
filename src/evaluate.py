"""Evaluation — compute metrics tables and render confusion matrices."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from . import config as C


def score_model(
    name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Return a dict of headline metrics."""
    y_pred = model.predict(X_test)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
        "weighted_f1": f1_score(y_test, y_pred, average="weighted"),
    }


def results_table(scores: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(scores).set_index("model")
    return df.round(4).sort_values("macro_f1", ascending=False)


def plot_confusion(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    title: str,
    save_path: Path | None = None,
) -> plt.Figure:
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    sns.heatmap(
        cm_norm,
        annot=cm,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Row-normalized rate"},
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches="tight")

    return fig


def full_classification_report(
    model, X_test: np.ndarray, y_test: np.ndarray, class_names: list[str]
) -> str:
    y_pred = model.predict(X_test)
    return classification_report(
        y_test, y_pred, target_names=class_names, digits=4
    )
