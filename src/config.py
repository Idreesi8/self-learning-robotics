"""Central configuration for paths, seeds, and hyperparameters."""

from pathlib import Path

# ---- Paths ----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

UCI_FILENAME = "sensor_readings_24.data"
RAW_FILE = RAW_DIR / UCI_FILENAME

# ---- Reproducibility ------------------------------------------------------
RANDOM_STATE = 42

# ---- Data -----------------------------------------------------------------
N_SENSORS = 24  # 24 ultrasonic sensors evenly spaced at 15° intervals
CLASS_LABELS = [
    "Move-Forward",
    "Slight-Right-Turn",
    "Sharp-Right-Turn",
    "Slight-Left-Turn",
]
FEATURE_NAMES = [f"u{i+1:02d}" for i in range(N_SENSORS)]  # u01..u24

TEST_SIZE = 0.20
VAL_SIZE = 0.10  # fraction of training set

# ---- Models ---------------------------------------------------------------
LR_PARAMS = {
    "C": 10.0,
    "max_iter": 5000,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "solver": "lbfgs",
}

KNN_PARAMS = {"n_neighbors": 7, "weights": "distance"}

DT_PARAMS = {
    "max_depth": 10,
    "min_samples_leaf": 5,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}

SVM_PARAMS = {
    "C": 10.0,
    "kernel": "rbf",
    "gamma": "scale",
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}

SGD_PARAMS = {  # online-learning baseline
    "loss": "log_loss",
    "penalty": "l2",
    "alpha": 1e-4,
    "learning_rate": "adaptive",
    "eta0": 0.1,
    "random_state": RANDOM_STATE,
}

RBF_SAMPLER_PARAMS = {
    "gamma": 0.1,
    "n_components": 300,
    "random_state": RANDOM_STATE,
}

# ---- Synthetic data generator --------------------------------------------
SYNTHETIC_N_SAMPLES = 5000
SYNTHETIC_NOISE = 0.35  # gaussian noise std added to sensor readings
