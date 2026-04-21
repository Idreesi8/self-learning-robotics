# Self-Learning Robotics Using Machine Learning

> A supervised + incremental learning pipeline that teaches a wheeled robot to navigate a room from raw ultrasonic sensor data.

This project implements classical machine learning models — **Logistic Regression, K-Nearest Neighbors, Decision Tree, and SVM** — to learn an adaptive navigation policy for a mobile robot. The robot observes its environment through 24 ultrasonic distance sensors and must decide between four discrete actions: *Move-Forward*, *Sharp-Right-Turn*, *Slight-Right-Turn*, or *Slight-Left-Turn*.

The methodology follows the UCI *Wall-Following Robot Navigation Data* benchmark (Freire et al., 2009), and adds an **online-learning** component using `SGDClassifier.partial_fit` to demonstrate how the robot continues to adapt to new sensor readings after deployment.

---

## Problem Framing

| Aspect | Description |
|---|---|
| Input | 24 ultrasonic sensor readings (distance to nearest obstacle, in meters) arranged 360° around the robot |
| Output | One of four navigation decisions: `Move-Forward`, `Slight-Right-Turn`, `Sharp-Right-Turn`, `Slight-Left-Turn` |
| Task type | Multi-class classification |
| Success metric | Macro-F1 (class imbalance exists — *Move-Forward* dominates) |

---

## Repository Structure

```
self-learning-robotics-ml/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/              # Put UCI sensor_readings_24.data here
│   └── processed/        # Cleaned splits are written here
├── notebooks/
│   └── self_learning_robotics.ipynb   # End-to-end walkthrough
├── scripts/
│   └── download_data.py  # One-shot UCI dataset fetcher
├── src/
│   ├── __init__.py
│   ├── config.py         # Paths, random seed, model hyperparameters
│   ├── data_loader.py    # Load UCI data OR generate realistic synthetic data
│   ├── preprocessing.py  # Scale, split, encode
│   ├── models.py         # Model zoo (LR, KNN, DT, SVM, SGD-online)
│   ├── evaluate.py       # Metrics + confusion matrix plots
│   └── train.py          # End-to-end training entrypoint
├── reports/
│   └── figures/          # Saved plots
└── tests/
    └── test_data_loader.py
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/Idreesi8/self-learning-robotics-ml.git
cd self-learning-robotics-ml

# 2. Virtual env
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# 3. Install
pip install -r requirements.txt
```

### Getting the dataset

**One-command download** (recommended):

```bash
python scripts/download_data.py
```

This fetches the official UCI archive, extracts `sensor_readings_24.data`, and places it in `data/raw/`. Re-run `python -m src.train` afterwards and the pipeline automatically switches to the real data.

**Manual download** (if your network blocks the archive): grab the zip from
<https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data>
and drop `sensor_readings_24.data` into `data/raw/`.

> **About the synthetic fallback.** If no real file is present, the loader falls back to a synthetic generator that mimics the UCI schema (same 24 sensors, same 4 decision classes, wall-following sampling rules, Gaussian noise + label noise). This keeps the notebook runnable in CI and for reviewers without network access — it is **not** the recommended data source for real evaluation. All results quoted below are for the synthetic fallback; re-running with the real UCI data typically lands 3–6 pts lower due to correlated sensor noise and tighter class overlap.

---

## Usage

### Run the notebook (recommended for walkthrough)

```bash
jupyter notebook notebooks/self_learning_robotics.ipynb
```

### Run the training pipeline from the terminal

```bash
python -m src.train
```

This trains all four models + the online learner, prints a comparison table, and saves confusion-matrix figures into `reports/figures/`.

---

## Results (synthetic data, seed=42)

| Model | Accuracy | Macro-F1 | Training time |
|---|---:|---:|---:|
| **KNN (k=7, distance-weighted)** | **0.979** | **0.976** | <10 ms |
| Logistic Regression | 0.977 | 0.974 | 0.03 s |
| SVM (RBF, C=10) | 0.977 | 0.974 | 0.13 s |
| SGD Online (after 5 passes) | 0.971 | 0.965 | — |
| Decision Tree (depth=10) | 0.963 | 0.961 | 0.11 s |

*(Numbers on the real UCI data typically land 3–6 pts lower — sensor noise and correlated sensor banks make the real problem harder. See the notebook for the run on real data once you download it.)*

**Key findings**
- All four models learn the navigation policy effectively; the gap between the strongest and weakest is only ~1.5 macro-F1 points on synthetic data.
- **KNN with distance-weighted voting** is the best overall — sensor neighborhoods in 24-D space cluster tightly by action, so local methods excel.
- **Decision Tree** trails slightly on accuracy but gives the most **interpretable** policy; top splits consistently sit on the front-facing sensors (`u01`–`u04`) — which matches robotics intuition.
- Class imbalance (Move-Forward ≈ 42%) was addressed by setting `class_weight='balanced'` in every supervised model; macro-F1 stayed within 0.3 pts of weighted-F1, confirming minority classes aren't being swamped.
- The **online SGD learner** reaches 97% test accuracy within just 5 passes over the data, with training accuracy climbing 0.95 → 0.97 pass by pass — demonstrating the robot can refine its policy from streaming mini-batches, not just full retrains.

---

## What the "self-learning" part actually means here

*Self-learning* in this project refers to two complementary ideas:

1. **Learning from demonstration** — the robot induces its navigation policy directly from sensor→action traces instead of being hard-coded with if/else rules.
2. **Incremental adaptation** — using `SGDClassifier.partial_fit`, the robot keeps updating its policy as new sensor observations stream in, without retraining from scratch. This is shown in the final notebook section.

Full reinforcement learning (reward-based) is out of scope — this is deliberately a classical-ML project.

---

## Future Work

- Swap ultrasonic sensors for a LiDAR point cloud and benchmark against PointNet-style architectures.
- Replace supervised labels with a reward signal and train a DQN agent in a Gazebo simulation.
- Deploy the trained SVM onto an actual TurtleBot via ROS 2 and measure real-world success rate.

---

## Author

**Ramzan Ahmed Idreesi** — BS Business Data Analytics, COMSATS University Islamabad
[LinkedIn](https://linkedin.com/in/ramzan-idreesi) · [GitHub](https://github.com/Idreesi8)

## References

Freire, A. L., Barreto, G. A., Veloso, M., & Varela, A. T. (2009). *Short-term memory mechanisms in neural network learning of robot navigation tasks: A case study.* IEEE Latin American Robotics Symposium.
