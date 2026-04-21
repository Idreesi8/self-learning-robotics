"""
Data loading for the wall-following robot navigation task.

Two paths:
  1. If the real UCI file `sensor_readings_24.data` is present in `data/raw/`,
     load it directly.
  2. Otherwise, generate a realistic synthetic dataset that mimics the UCI
     schema (24 ultrasonic sensors + 4 navigation-decision classes).

The synthetic generator encodes simple wall-following decision rules, then
adds Gaussian noise and small label-flip noise so that the problem is
non-trivially learnable (LR < KNN < DT ~ SVM on held-out data).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_dataset() -> tuple[pd.DataFrame, bool]:
    """Return a dataframe with 24 sensor columns + `action` label.

    Returns
    -------
    df : pd.DataFrame
    used_real : bool
        True if the real UCI file was loaded; False if synthetic fallback.
    """
    if C.RAW_FILE.exists():
        df = _load_uci(C.RAW_FILE)
        return df, True

    df = generate_synthetic(
        n_samples=C.SYNTHETIC_N_SAMPLES,
        noise=C.SYNTHETIC_NOISE,
        seed=C.RANDOM_STATE,
    )
    return df, False


# ---------------------------------------------------------------------------
# UCI loader
# ---------------------------------------------------------------------------
def _load_uci(path) -> pd.DataFrame:
    """Load the raw UCI `sensor_readings_24.data` file.

    The file is comma-separated, no header; the last column is the class label
    as a text string ("Move-Forward", "Slight-Right-Turn", ...).
    """
    cols = C.FEATURE_NAMES + ["action"]
    df = pd.read_csv(path, header=None, names=cols)
    df["action"] = df["action"].str.strip()
    # Keep only the 4 known classes (defensive)
    df = df[df["action"].isin(C.CLASS_LABELS)].reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Synthetic generator
# ---------------------------------------------------------------------------
def generate_synthetic(
    n_samples: int = 5000,
    noise: float = 0.08,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic Wall-Following-Robot-style dataset.

    The robot follows a wall on its RIGHT side. Sensors are numbered u01..u24
    counterclockwise starting from directly ahead:
        u01..u04  → front arc
        u05..u10  → right side (wall side)
        u11..u14  → rear
        u15..u20  → left side
        u21..u24  → front-left arc

    Distance readings are in meters, clipped to [0.02, 5.0].
    """
    rng = np.random.default_rng(seed)
    n = n_samples

    # Priors over the four decisions — matches the UCI dataset distribution
    # (Move-Forward ≈ 40%, rest spread among turns).
    priors = np.array([0.42, 0.25, 0.17, 0.16])
    labels = rng.choice(len(C.CLASS_LABELS), size=n, p=priors)

    X = np.empty((n, C.N_SENSORS), dtype=float)

    # Region indices (0-based python slicing)
    FRONT = slice(0, 4)     # u01..u04
    RIGHT = slice(4, 10)    # u05..u10  (wall side)
    REAR = slice(10, 14)    # u11..u14
    LEFT = slice(14, 20)    # u15..u20
    FRONT_LEFT = slice(20, 24)  # u21..u24

    for i, y in enumerate(labels):
        row = _sample_row(y, rng, FRONT, RIGHT, REAR, LEFT, FRONT_LEFT)
        X[i] = row

    # Add Gaussian measurement noise, clip to physical sensor range
    X += rng.normal(0.0, noise, size=X.shape)
    X = np.clip(X, 0.02, 5.0)

    # Build dataframe
    df = pd.DataFrame(X, columns=C.FEATURE_NAMES)
    df["action"] = [C.CLASS_LABELS[y] for y in labels]

    # Simulate label noise (~3% — real sensor-demonstration data has some)
    flip_mask = rng.random(n) < 0.03
    if flip_mask.any():
        alt = rng.integers(0, 4, size=flip_mask.sum())
        df.loc[flip_mask, "action"] = [C.CLASS_LABELS[a] for a in alt]

    # Shuffle
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def _sample_row(
    y: int,
    rng: np.random.Generator,
    FRONT: slice,
    RIGHT: slice,
    REAR: slice,
    LEFT: slice,
    FRONT_LEFT: slice,
) -> np.ndarray:
    """Sample one sensor row conditioned on the action label.

    Encodes simple wall-following logic:
      0 Move-Forward       — front clear, wall at moderate right distance
      1 Slight-Right-Turn  — wall drifting far to the right (correct toward it)
      2 Sharp-Right-Turn   — front blocked, right side has clear opening
      3 Slight-Left-Turn   — front obstacle close, mild evasion
    """
    row = np.empty(24)

    # Baseline: open space everywhere (~4 m clear)
    row[:] = rng.uniform(3.5, 5.0, size=24)

    if y == 0:  # Move-Forward
        row[FRONT] = rng.uniform(2.5, 5.0, size=4)     # clear ahead
        row[RIGHT] = rng.uniform(0.6, 1.2, size=6)     # wall present on right
        row[LEFT] = rng.uniform(3.0, 5.0, size=6)

    elif y == 1:  # Slight-Right-Turn (wall drifted too far right)
        row[FRONT] = rng.uniform(2.0, 5.0, size=4)     # still mostly clear
        row[RIGHT] = rng.uniform(1.6, 3.0, size=6)     # wall now further
        row[LEFT] = rng.uniform(3.5, 5.0, size=6)

    elif y == 2:  # Sharp-Right-Turn (front blocked, right opens up)
        row[FRONT] = rng.uniform(0.4, 1.2, size=4)     # obstacle close ahead
        row[RIGHT] = rng.uniform(2.5, 5.0, size=6)     # opening on right
        row[LEFT] = rng.uniform(0.8, 2.5, size=6)

    else:  # y == 3, Slight-Left-Turn (front has obstacle, mild evasion left)
        row[FRONT] = rng.uniform(1.0, 2.0, size=4)
        row[FRONT_LEFT] = rng.uniform(2.5, 5.0, size=4)
        row[RIGHT] = rng.uniform(0.5, 1.2, size=6)
        row[LEFT] = rng.uniform(2.0, 5.0, size=6)

    row[REAR] = rng.uniform(2.5, 5.0, size=4)  # rear mostly irrelevant
    return row


if __name__ == "__main__":
    df, used_real = load_dataset()
    src = "UCI (real)" if used_real else "synthetic"
    print(f"Loaded {len(df):,} rows from {src} source.")
    print("\nClass distribution:")
    print(df["action"].value_counts(normalize=True).round(3))
