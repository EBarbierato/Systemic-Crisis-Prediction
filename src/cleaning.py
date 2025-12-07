# src/cleaning.py
"""
Cleaning and preprocessing utilities used BEFORE any model fitting.

This module performs ONLY:
    - Outlier masking via IQR
    - Missingness diagnostics
    - Optional removal of constant features

NO IMPUTATION IS DONE HERE. That is strictly fold-wise in training,
to prevent temporal leakage.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Tuple, List

from src.config import Config


# -------------------------------------------------------------------
# IQR-based outlier masking
# -------------------------------------------------------------------

def mask_outliers_iqr(df: pd.DataFrame, factor: float = 1.5) -> pd.DataFrame:
    """
    Replace values outside [Q1 - factor*IQR, Q3 + factor*IQR] with NaN.

    This avoids hard-coded winsorization and preserves uncertainty until CV-fold imputation.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        series = df[col]
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        mask = (series < lower) | (series > upper)
        df.loc[mask, col] = np.nan

    return df


# -------------------------------------------------------------------
# Missingness diagnostics
# -------------------------------------------------------------------

def summarize_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute missing-value counts and percentages for documentation.
    """
    total = len(df)
    miss = df.isna().sum()
    pct = miss / total * 100
    summary = pd.DataFrame({"missing_count": miss, "missing_pct": pct})
    return summary.sort_values("missing_pct", ascending=False)


# -------------------------------------------------------------------
# Constant / near-constant columns
# -------------------------------------------------------------------

def detect_constant_columns(
    df: pd.DataFrame,
    near_zero_threshold: float = 1e-9,
    print_output: bool = True,
) -> List[str]:
    """
    Detect columns with zero variance (or nearly zero).

    These cannot contribute predictive signal and often cause numerical issues.
    """
    const_cols = []
    for col in df.columns:
        s = df[col]
        if not np.issubdtype(s.dtype, np.number):
            continue

        if s.std(skipna=True) < near_zero_threshold:
            const_cols.append(col)

    if print_output and const_cols:
        print(f"[Cleaning] Detected {len(const_cols)} constant/near-constant columns:")
        for c in const_cols:
            print("  -", c)

    return const_cols


def drop_constant_columns(df: pd.DataFrame, const_cols: List[str]) -> pd.DataFrame:
    """Remove constant or near-constant columns."""
    if not const_cols:
        return df
    return df.drop(columns=const_cols)


# -------------------------------------------------------------------
# Main cleaning entry point
# -------------------------------------------------------------------

def clean_dataset_basic(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Execute all cleaning steps BEFORE feature engineering:

        1. Mask outliers (IQR)
        2. Detect constant columns
        3. Drop constant columns (optional, but recommended)

    Imputation is intentionally NOT performed here.
    """
    # 1) Outlier masking
    df_clean = mask_outliers_iqr(df, factor=1.5)

    # 2) Detect constant features
    const_cols = detect_constant_columns(df_clean, print_output=True)

    # 3) Drop constant features
    df_clean = drop_constant_columns(df_clean, const_cols)

    print(f"[Cleaning] Final cleaned dataset shape: {df_clean.shape}")
    return df_clean
