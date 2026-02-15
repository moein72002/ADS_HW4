"""Imbalanced-learning helpers for HW4 Part 2."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import pairwise_distances
from sklearn.utils import check_random_state

from .data_utils import evaluate_predictions

try:
    from imblearn.over_sampling import SMOTE as ImbSMOTE
except Exception:  # pragma: no cover - optional dependency
    ImbSMOTE = None


def class_distribution(y) -> dict[Any, int]:
    return dict(Counter(np.asarray(y).tolist()))


def _as_frame(X):
    if isinstance(X, pd.DataFrame):
        return X.copy()
    return pd.DataFrame(X)


def _as_series(y):
    if isinstance(y, pd.Series):
        return y.copy()
    return pd.Series(y)


def _compute_fill_values(train_df: pd.DataFrame) -> dict[Any, Any]:
    """Compute per-column fill values from training data only."""
    fill_values: dict[Any, Any] = {}
    for col in train_df.columns:
        series = train_df[col]
        if pd.api.types.is_numeric_dtype(series):
            val = series.median()
            if pd.isna(val):
                val = 0.0
        else:
            mode = series.mode(dropna=True)
            val = mode.iloc[0] if not mode.empty else "missing"
        fill_values[col] = val
    return fill_values


def _impute_train_test(X_train, X_test):
    """
    Fill missing values using statistics computed on X_train.

    This keeps evaluation fair and avoids NaN-related estimator failures.
    """
    Xtr = _as_frame(X_train)
    Xte = _as_frame(X_test)
    fill_values = _compute_fill_values(Xtr)
    Xtr = Xtr.fillna(fill_values)
    Xte = Xte.fillna(fill_values)
    return Xtr, Xte


def random_undersample(X, y, ratio: float = 1.0, random_state: int = 42):
    """
    Undersample majority class.

    ratio means minority/majority after undersampling.
    ratio=1.0 creates fully balanced classes.
    """
    Xf = _as_frame(X)
    ys = _as_series(y)
    counts = ys.value_counts()
    if len(counts) != 2:
        raise ValueError("Current helper supports binary classes only.")
    min_class = counts.idxmin()
    maj_class = counts.idxmax()
    n_min = int(counts[min_class])
    n_maj_target = max(int(n_min / ratio), n_min)

    rng = check_random_state(random_state)
    idx_min = ys[ys == min_class].index.to_numpy()
    idx_maj = ys[ys == maj_class].index.to_numpy()
    if n_maj_target > len(idx_maj):
        n_maj_target = len(idx_maj)
    keep_maj = rng.choice(idx_maj, size=n_maj_target, replace=False)
    keep = np.concatenate([idx_min, keep_maj])
    rng.shuffle(keep)
    return Xf.loc[keep].reset_index(drop=True), ys.loc[keep].reset_index(drop=True)


def random_oversample(X, y, ratio: float = 1.0, random_state: int = 42):
    """
    Oversample minority class with replacement.

    ratio means minority/majority after oversampling.
    ratio=1.0 creates fully balanced classes.
    """
    Xf = _as_frame(X)
    ys = _as_series(y)
    counts = ys.value_counts()
    if len(counts) != 2:
        raise ValueError("Current helper supports binary classes only.")
    min_class = counts.idxmin()
    maj_class = counts.idxmax()
    n_maj = int(counts[maj_class])
    n_min_target = min(max(int(ratio * n_maj), counts[min_class]), 5 * n_maj)

    rng = check_random_state(random_state)
    idx_min = ys[ys == min_class].index.to_numpy()
    idx_maj = ys[ys == maj_class].index.to_numpy()
    extra = rng.choice(idx_min, size=n_min_target - len(idx_min), replace=True)
    keep = np.concatenate([idx_maj, idx_min, extra])
    rng.shuffle(keep)
    return Xf.loc[keep].reset_index(drop=True), ys.loc[keep].reset_index(drop=True)


def _simple_smote_numeric(X, y, ratio: float = 1.0, k_neighbors: int = 5, random_state: int = 42):
    """Lightweight SMOTE fallback for numeric-only features."""
    Xf = _as_frame(X)
    ys = _as_series(y)
    if not all(pd.api.types.is_numeric_dtype(dt) or pd.api.types.is_bool_dtype(dt) for dt in Xf.dtypes):
        raise ValueError("Fallback SMOTE supports only numeric features.")

    counts = ys.value_counts()
    if len(counts) != 2:
        raise ValueError("Current helper supports binary classes only.")
    min_class = counts.idxmin()
    maj_class = counts.idxmax()

    n_maj = int(counts[maj_class])
    n_min = int(counts[min_class])
    n_min_target = max(int(ratio * n_maj), n_min)
    n_new = n_min_target - n_min
    if n_new <= 0:
        return Xf.copy(), ys.copy()

    X_min = Xf[ys == min_class].astype(float).to_numpy()
    rng = check_random_state(random_state)

    # Pairwise distances among minority points and nearest-neighbor indices.
    dists = pairwise_distances(X_min, X_min)
    np.fill_diagonal(dists, np.inf)
    nn_idx = np.argsort(dists, axis=1)[:, : max(1, min(k_neighbors, len(X_min) - 1))]

    synthetic = []
    for _ in range(n_new):
        i = rng.randint(0, len(X_min))
        j = nn_idx[i, rng.randint(0, nn_idx.shape[1])]
        lam = rng.rand()
        synthetic.append(X_min[i] + lam * (X_min[j] - X_min[i]))

    X_syn = pd.DataFrame(np.asarray(synthetic), columns=Xf.columns)
    y_syn = pd.Series([min_class] * len(X_syn))
    X_out = pd.concat([Xf.reset_index(drop=True), X_syn], ignore_index=True)
    y_out = pd.concat([ys.reset_index(drop=True), y_syn], ignore_index=True)
    return X_out, y_out


def smote_resample(X, y, ratio: float = 1.0, random_state: int = 42):
    """
    Use imbalanced-learn SMOTE if installed; otherwise use numeric fallback.
    """
    if ImbSMOTE is not None:
        sampler = ImbSMOTE(
            sampling_strategy=ratio,
            random_state=random_state,
            k_neighbors=5,
        )
        return sampler.fit_resample(X, y)
    return _simple_smote_numeric(X, y, ratio=ratio, random_state=random_state)


def compute_balanced_class_weights(y) -> dict[Any, float]:
    ys = _as_series(y)
    counts = ys.value_counts().sort_index()
    n_samples = float(len(ys))
    n_classes = float(len(counts))
    weights = {cls: n_samples / (n_classes * count) for cls, count in counts.items()}
    return weights


def fit_and_evaluate_strategy(
    X_train,
    y_train,
    X_test,
    y_test,
    base_model,
    strategy_name: str,
    ratio: float = 1.0,
    random_state: int = 42,
) -> tuple[dict[str, float], Any]:
    model = clone(base_model)
    # Impute first so all strategies, including SMOTE, receive finite inputs.
    X_train_imp, X_test_imp = _impute_train_test(X_train, X_test)
    X_res, y_res = X_train_imp, y_train

    if strategy_name == "baseline":
        pass
    elif strategy_name == "undersample":
        X_res, y_res = random_undersample(X_train_imp, y_train, ratio=ratio, random_state=random_state)
    elif strategy_name == "oversample":
        X_res, y_res = random_oversample(X_train_imp, y_train, ratio=ratio, random_state=random_state)
    elif strategy_name == "smote":
        X_res, y_res = smote_resample(X_train_imp, y_train, ratio=ratio, random_state=random_state)
    elif strategy_name == "cost_sensitive":
        if hasattr(model, "set_params"):
            model.set_params(class_weight=compute_balanced_class_weights(y_train))
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    model.fit(X_res, y_res)
    y_pred = model.predict(X_test_imp)
    y_score = model.predict_proba(X_test_imp)[:, 1] if hasattr(model, "predict_proba") else None
    metrics = evaluate_predictions(y_test, y_pred, y_score=y_score)
    metrics.update(
        {
            "strategy": strategy_name,
            "ratio": ratio,
            "train_size": len(y_res),
        }
    )
    return metrics, model
