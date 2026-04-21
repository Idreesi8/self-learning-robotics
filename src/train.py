"""End-to-end training: load data -> preprocess -> fit all models -> report.

Run from project root:

    python -m src.train
"""

from __future__ import annotations

import time

import numpy as np

from . import config as C
from . import data_loader, evaluate, models, preprocessing


def main() -> None:
    print("=" * 70)
    print("Self-Learning Robotics - Training Pipeline")
    print("=" * 70)

    # 1. Data
    df, used_real = data_loader.load_dataset()
    src = "UCI (real)" if used_real else "synthetic fallback"
    print(f"\n[1/4] Loaded {len(df):,} rows from {src} source.")
    print("      Class distribution:")
    for cls, frac in df["action"].value_counts(normalize=True).items():
        print(f"        {cls:<20s} {frac:6.2%}")

    # 2. Preprocess
    splits = preprocessing.prepare(df)
    print(
        f"\n[2/4] Splits: train={len(splits.y_train):,} | "
        f"val={len(splits.y_val):,} | test={len(splits.y_test):,}"
    )

    # 3. Train the four supervised baselines
    print("\n[3/4] Training classical ML models...")
    scores = []
    trained = {}
    for name, factory in models.MODEL_REGISTRY.items():
        model = factory()
        t0 = time.time()
        model.fit(splits.X_train, splits.y_train)
        dt = time.time() - t0
        m = evaluate.score_model(name, model, splits.X_test, splits.y_test)
        m["train_seconds"] = round(dt, 3)
        scores.append(m)
        trained[name] = model
        print(
            f"      {name:<20s}  acc={m['accuracy']:.4f}  "
            f"macro-F1={m['macro_f1']:.4f}  ({dt:.2f}s)"
        )

    # 4. Online (incremental) learner — the "self-learning" demo
    # RBFSampler maps scaled features into a high-dimensional space so that
    # the linear SGD learner can approximate an RBF-kernel decision boundary.
    print("\n[4/4] Fitting online learner (RBFSampler + SGDClassifier.partial_fit)...")
    rbf = models.build_rbf_sampler()
    X_train_rbf = rbf.fit_transform(splits.X_train)
    X_val_rbf = rbf.transform(splits.X_val)
    X_test_rbf = rbf.transform(splits.X_test)

    online = models.build_sgd_online()
    classes = np.unique(splits.y_train)
    history = models.fit_online(
        online,
        X_train_rbf,
        splits.y_train,
        classes=classes,
        X_val=X_val_rbf,
        y_val=splits.y_val,
        patience=3,
    )
    label = f"SGD Online ({len(history)} passes)"
    m_online = evaluate.score_model(label, online, X_test_rbf, splits.y_test)
    scores.append(m_online)
    print(
        f"      Pass-by-pass train acc: "
        + " -> ".join(f"{a:.3f}" for a in history)
    )
    print(
        f"      Final test acc={m_online['accuracy']:.4f}  "
        f"macro-F1={m_online['macro_f1']:.4f}"
    )

    # Report
    table = evaluate.results_table(scores)
    print("\n" + "=" * 70)
    print("RESULTS (sorted by macro-F1)")
    print("=" * 70)
    print(table.to_string())

    # Save confusion matrix for the best model
    best_name = table.index[0]
    is_online = best_name not in trained
    best_model = trained.get(best_name) or online
    X_best_test = X_test_rbf if is_online else splits.X_test
    safe_name = (
        best_name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("=", "")
    )
    fig_path = C.FIGURES_DIR / f"confusion_{safe_name}.png"
    evaluate.plot_confusion(
        best_model,
        X_best_test,
        splits.y_test,
        splits.class_names,
        title=f"Confusion Matrix - {best_name}",
        save_path=fig_path,
    )
    print(f"\nSaved confusion matrix -> {fig_path.relative_to(C.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
