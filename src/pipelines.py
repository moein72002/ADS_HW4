"""Pandas + scikit-learn pipelines used in HW4 Part 1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_utils import evaluate_predictions

# Required for IterativeImputer.
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer


def validate_required_columns(df: pd.DataFrame, required: Iterable[str]) -> pd.DataFrame:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def standardize_missing_tokens(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common textual missing markers."""
    out = df.copy()
    for col in out.select_dtypes(include=["object"]).columns:
        out[col] = out[col].replace(
            {"": np.nan, "NA": np.nan, "N/A": np.nan, "null": np.nan, "None": np.nan}
        )
    return out


def trim_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include=["object"]).columns:
        out[col] = out[col].astype(str).str.strip()
    return out


def drop_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates().reset_index(drop=True)


def clip_outliers_iqr(df: pd.DataFrame, numeric_cols: list[str], iqr_multiplier: float = 1.5) -> pd.DataFrame:
    out = df.copy()
    for col in numeric_cols:
        q1 = out[col].quantile(0.25)
        q3 = out[col].quantile(0.75)
        iqr = q3 - q1
        low = q1 - iqr_multiplier * iqr
        high = q3 + iqr_multiplier * iqr
        out[col] = out[col].clip(lower=low, upper=high)
    return out


def run_cleaning_pipeline(
    df: pd.DataFrame,
    required_cols: list[str],
    numeric_cols: list[str],
) -> pd.DataFrame:
    """Example of chained pandas cleaning pipeline."""
    return (
        df.pipe(validate_required_columns, required=required_cols)
        .pipe(standardize_missing_tokens)
        .pipe(trim_string_columns)
        .pipe(drop_duplicate_rows)
        .pipe(clip_outliers_iqr, numeric_cols=numeric_cols)
    )


def make_numeric_imputer(strategy: str):
    strategy = strategy.lower()
    if strategy == "mean":
        return SimpleImputer(strategy="mean")
    if strategy == "median":
        return SimpleImputer(strategy="median")
    if strategy == "knn":
        return KNNImputer(n_neighbors=5)
    if strategy == "iterative":
        return IterativeImputer(random_state=42, max_iter=15, sample_posterior=False)
    raise ValueError("strategy must be one of: mean, median, knn, iterative")


def build_preprocessor(X: pd.DataFrame, imputer_strategy: str = "median") -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", make_numeric_imputer(imputer_strategy)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )


def build_end_to_end_pipeline(
    X: pd.DataFrame,
    imputer_strategy: str = "median",
    classifier=None,
) -> Pipeline:
    if classifier is None:
        classifier = LogisticRegression(max_iter=300, class_weight=None)

    preprocessor = build_preprocessor(X, imputer_strategy=imputer_strategy)
    return Pipeline(steps=[("preprocess", preprocessor), ("clf", classifier)])


@dataclass
class ImputationRunResult:
    strategy: str
    f1_macro: float
    metrics: dict[str, float]


def compare_imputation_strategies(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train,
    y_test,
    classifier=None,
    strategies: tuple[str, ...] = ("mean", "median", "knn", "iterative"),
) -> pd.DataFrame:
    rows: list[dict] = []
    for strategy in strategies:
        model = build_end_to_end_pipeline(
            X_train,
            imputer_strategy=strategy,
            classifier=classifier if classifier is not None else LogisticRegression(max_iter=300),
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_score = None
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_pred, y_score=y_score)
        rows.append({"strategy": strategy, **metrics})
    out = pd.DataFrame(rows).sort_values(by="f1_macro", ascending=False).reset_index(drop=True)
    return out


def quick_fit_and_score(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train,
    y_test,
    imputer_strategy: str = "median",
) -> tuple[Pipeline, float]:
    model = build_end_to_end_pipeline(X_train, imputer_strategy=imputer_strategy)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, float(f1_score(y_test, y_pred, average="macro"))

