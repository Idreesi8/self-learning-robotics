"""Model zoo — one factory per model, plus an online-learner wrapper."""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from . import config as C


def build_logistic_regression() -> ClassifierMixin:
    return Pipeline([
        ("rbf", RBFSampler(**C.RBF_SAMPLER_PARAMS)),
        ("lr", LogisticRegression(**C.LR_PARAMS)),
    ])


def build_knn() -> ClassifierMixin:
    return KNeighborsClassifier(**C.KNN_PARAMS)


def build_decision_tree() -> ClassifierMixin:
    return DecisionTreeClassifier(**C.DT_PARAMS)


def build_svm() -> ClassifierMixin:
    return SVC(**C.SVM_PARAMS, probability=False)


def build_sgd_online() -> ClassifierMixin:
    return SGDClassifier(**C.SGD_PARAMS)


def build_rbf_sampler() -> RBFSampler:
    """Random Fourier feature map — approximates an RBF kernel for online SGD."""
    return RBFSampler(**C.RBF_SAMPLER_PARAMS)


# Convenient registry used by train.py and the notebook
MODEL_REGISTRY: dict[str, Callable[[], ClassifierMixin]] = {
    "Kernelized LR": build_logistic_regression,
    "KNN (k=7)": build_knn,
    "Decision Tree": build_decision_tree,
    "SVM (RBF)": build_svm,
}


# ---------------------------------------------------------------------------
# Online (incremental) learning — the "self-learning" angle
# ---------------------------------------------------------------------------
def fit_online(
    model: SGDClassifier,
    X: np.ndarray,
    y: np.ndarray,
    classes: np.ndarray,
    batch_size: int = 128,
    n_passes: int = 20,
    shuffle: bool = True,
    seed: int = C.RANDOM_STATE,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    patience: int = 3,
) -> list[float]:
    """Fit an SGDClassifier by streaming mini-batches via `partial_fit`.

    Simulates the robot receiving small bursts of new sensor readings after
    deployment and updating its policy online, without retraining from scratch.

    Class imbalance is handled via per-sample weights (partial_fit does not
    accept the `class_weight='balanced'` shortcut).

    When X_val/y_val are provided, training stops early if val accuracy does
    not improve for `patience` consecutive passes.

    Returns
    -------
    history : list[float]
        Running training accuracy after each pass (up to early-stop point).
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    sample_weight = compute_sample_weight(class_weight="balanced", y=y)
    history: list[float] = []
    best_val_acc = -1.0
    no_improve = 0

    for _ in range(n_passes):
        order = rng.permutation(n) if shuffle else np.arange(n)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            model.partial_fit(
                X[idx],
                y[idx],
                classes=classes,
                sample_weight=sample_weight[idx],
            )

        history.append(float(model.score(X, y)))

        if X_val is not None:
            val_acc = float(model.score(X_val, y_val))
            if val_acc > best_val_acc + 1e-4:
                best_val_acc = val_acc
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    return history
