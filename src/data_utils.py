"""Shared utilities for reproducible experiments and evaluation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds for numpy/random and torch if available."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        # Torch is optional for tabular-only sections.
        pass


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def maybe_load_csv(path: str | Path | None) -> pd.DataFrame | None:
    """Load a CSV if it exists; otherwise return None."""
    if path is None:
        return None
    candidate = Path(path)
    if not candidate.exists():
        return None
    return pd.read_csv(candidate)


def load_or_create_imbalanced_tabular(
    csv_path: str | Path | None = None,
    target_col: str = "target",
    random_state: int = 42,
) -> tuple[pd.DataFrame, str]:
    """
    Load local dataset if available; otherwise generate a synthetic imbalanced one.

    Returns:
      (df, target_column_name)
    """
    df = maybe_load_csv(csv_path)
    if df is not None and target_col in df.columns:
        return df, target_col

    X, y = make_classification(
        n_samples=6000,
        n_features=14,
        n_informative=8,
        n_redundant=2,
        n_classes=2,
        weights=[0.9, 0.1],
        flip_y=0.01,
        random_state=random_state,
    )
    columns = [f"num_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=columns)
    # Create a couple of categorical columns for encoding pipelines.
    df["cat_region"] = pd.cut(df["num_0"], bins=4, labels=["A", "B", "C", "D"]).astype(str)
    df["cat_bucket"] = pd.cut(df["num_1"], bins=3, labels=["low", "mid", "high"]).astype(str)
    df[target_col] = y

    # Inject some missing values to make imputation comparisons meaningful.
    mask = np.random.default_rng(random_state).random(df.shape[0]) < 0.06
    df.loc[mask, "num_2"] = np.nan
    mask = np.random.default_rng(random_state + 1).random(df.shape[0]) < 0.05
    df.loc[mask, "cat_region"] = np.nan
    return df, target_col


def split_xy(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standard classification metrics with minority sensitivity."""
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_min, recall_min, f1_min, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=1, average="binary", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_macro),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_minority": float(f1_min),
        "precision_minority": float(precision_min),
        "recall_minority": float(recall_min),
    }
    if y_score is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except Exception:
            pass
    return metrics


def print_classification_report(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> None:
    print(classification_report(y_true, y_pred, zero_division=0))


def plot_confusion(y_true: Any, y_pred: Any, title: str = "Confusion Matrix") -> None:
    disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, cmap="Blues")
    disp.ax_.set_title(title)
    plt.tight_layout()
    plt.show()


def save_table(df: pd.DataFrame, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".csv":
        df.to_csv(target, index=False)
    elif target.suffix.lower() == ".json":
        target.write_text(df.to_json(orient="records", indent=2))
    else:
        raise ValueError("Use .csv or .json for table output")


def save_metrics(metrics: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metrics, indent=2))

