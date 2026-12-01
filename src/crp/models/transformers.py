"""Custom sklearn transformers shipped inside the MLflow model (logged with code_paths)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CategoryAligner(BaseEstimator, TransformerMixin):
    """Fix categorical levels at fit time so training and serving encode categories identically.
    Unseen levels at serving time become NaN (LightGBM treats them as missing)."""

    def __init__(self, cat_cols: list[str] | None = None):
        self.cat_cols = cat_cols

    def fit(self, X: pd.DataFrame, y=None):
        self.cat_cols_ = list(self.cat_cols or [])
        self.categories_ = {c: sorted(pd.Series(X[c]).dropna().astype(str).unique()) for c in self.cat_cols_}
        self.columns_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).reindex(columns=self.columns_).copy()
        for c in self.columns_:
            if c in self.categories_:
                X[c] = pd.Categorical(X[c].astype("string"), categories=self.categories_[c])
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each numeric column to its [lower, upper] training quantiles (robust to outliers
    such as negative bureau debt, which would otherwise dominate a linear model)."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


class ToObject(BaseEstimator, TransformerMixin):
    """Categorical/str columns -> object with an explicit 'missing' level (for OneHotEncoder)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return pd.DataFrame(X).astype(object).where(pd.DataFrame(X).notna(), "missing").astype(str)
