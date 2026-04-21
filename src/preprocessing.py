"""Preprocessing helpers: label encoding, train/val/test splits, scaling."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from . import config as C


@dataclass
class SplitData:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    label_encoder: LabelEncoder

    @property
    def class_names(self) -> list[str]:
        return list(self.label_encoder.classes_)


def prepare(df: pd.DataFrame) -> SplitData:
    """Encode labels, perform stratified train/val/test splits, scale features."""
    X = df[C.FEATURE_NAMES].to_numpy()
    le = LabelEncoder()
    y = le.fit_transform(df["action"].to_numpy())

    # 80/20 train+val / test
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y,
        test_size=C.TEST_SIZE,
        stratify=y,
        random_state=C.RANDOM_STATE,
    )

    # Carve validation slice from the train+val pool
    val_frac_of_tv = C.VAL_SIZE / (1.0 - C.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv,
        test_size=val_frac_of_tv,
        stratify=y_tv,
        random_state=C.RANDOM_STATE,
    )

    # Scale using training statistics only
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    return SplitData(
        X_train=X_train_s,
        X_val=X_val_s,
        X_test=X_test_s,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        scaler=scaler,
        label_encoder=le,
    )
