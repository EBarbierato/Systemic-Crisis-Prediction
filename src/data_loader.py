# src/data_loader.py
"""
Data loading, alignment, and recession-series ingestion.

This module is responsible for:
    - Loading all macroeconomic and institutional time series
    - Monthly resampling
    - Prefixing series by file name
    - Outer-joining all sources
    - Loading recession calendars (optional)
"""

from __future__ import annotations
import os
import pandas as pd
import numpy as np
from typing import List, Optional

from src.config import Config


# -------------------------------------------------------------------
# Helper functions
# -------------------------------------------------------------------

def ensure_datetime_index(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Ensure Date column exists, is datetime, and becomes index."""
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in dataframe.")
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    return df.set_index(date_col).sort_index()


def resample_monthly(df: pd.DataFrame, how: str = "start") -> pd.DataFrame:
    """
    Convert to monthly frequency.
    'start' → MS (month start), taking last available observation
    'end'   → M (month end)
    """
    if how == "start":
        return df.resample("MS").last()
    elif how == "end":
        return df.resample("M").last()
    else:
        raise ValueError("monthly_align must be 'start' or 'end'")


# -------------------------------------------------------------------
# Excel file list (flexible extension)
# -------------------------------------------------------------------

EXCEL_FILES = [
    "inflation_rate.xlsx",
    "interest_rate.xlsx",
    "unemployment_rate.xlsx",
    "market_indices.xlsx",
    "institutions_CDS.xlsx",
    "institutions_TP.xlsx",
    "institutions_Return.xlsx",
]


# -------------------------------------------------------------------
# Load a single Excel file
# -------------------------------------------------------------------

def load_single_excel(path: str, cfg: Config, prefix: str) -> pd.DataFrame:
    """Load and align a single Excel file."""
    df = pd.read_excel(path)
    df = ensure_datetime_index(df, cfg.date_column)
    df = resample_monthly(df, how=cfg.monthly_align)

    # Prefix all columns except index
    df = df.add_prefix(prefix + "_")
    return df


# -------------------------------------------------------------------
# Main loader: load all macro + institutional files
# -------------------------------------------------------------------

def load_all_timeseries(cfg: Config) -> pd.DataFrame:
    """
    Load all Excel files, resample monthly, and outer-join them into one dataframe.

    Output shape: (T months, K variables)
    """
    frames: List[pd.DataFrame] = []

    for fname in EXCEL_FILES:
        path = os.path.join(cfg.data_dir, fname)
        if not os.path.exists(path):
            print(f"[WARN] Missing file: {fname}, skipping.")
            continue

        prefix = os.path.splitext(fname)[0]  # remove .xlsx
        try:
            df = load_single_excel(path, cfg, prefix=prefix)
            frames.append(df)
        except Exception as e:
            print(f"[ERROR] Could not read {fname}: {e}")
            continue

    if not frames:
        raise RuntimeError("No valid Excel files loaded. Check data directory.")

    # Full outer join across all time series
    combined = pd.concat(frames, axis=1, join="outer").sort_index()

    print(f"[DataLoader] Loaded dataset with shape {combined.shape}")
    return combined


# -------------------------------------------------------------------
# Recession calendar loading
# -------------------------------------------------------------------

def load_recession_series(cfg: Config) -> Optional[pd.Series]:
    """
    Load optional recession calendar from CSV:

        date,recession_flag
        1960-01-01,0
        1960-02-01,1
        ...

    Returns:
        pd.Series indexed by datetime with values 0/1,
        OR None if file is absent.
    """
    path = os.path.join(cfg.data_dir, cfg.recession_file)
    if not os.path.exists(path):
        print("[DataLoader] No recession file found. Continuing without recession labels.")
        return None

    df = pd.read_csv(path)
    if "date" not in df.columns or "recession_flag" not in df.columns:
        raise ValueError(
            "Recession file must contain columns: 'date', 'recession_flag'"
        )

    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    print("[DataLoader] Recession calendar loaded.")
    return df["recession_flag"].astype(int)


# -------------------------------------------------------------------
# Convenience wrapper for main pipeline
# -------------------------------------------------------------------

def load_raw_and_auxiliary(cfg: Config):
    """
    Main entry point for the pipeline.

    Returns:
        combined   → full macro+institution dataframe
        recession  → optional recession pd.Series
    """
    combined = load_all_timeseries(cfg)
    recession = load_recession_series(cfg)
    return combined, recession
