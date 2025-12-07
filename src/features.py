# src/features.py
"""
Feature engineering for crisis prediction.

Given a cleaned, aligned macro+institution dataset, this module builds
a time-varying feature matrix using rolling windows:

    - Network-level systemic indicators (via src.networks)
    - CDS stress metrics (level, change, dispersion)
    - Macro snapshot at each time t

It then augments these with:
    - Time derivatives of key systemic indicators
    - Lags of systemic and CDS variables
    - Macro differences

No imputation, scaling, or PCA is performed here.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

from src.config import Config
from src.networks import build_network_and_stats


# -------------------------------------------------------------------
# Column pattern helpers
# -------------------------------------------------------------------

MACRO_PREFIXES = [
    "inflation_rate_",
    "unemployment_rate_",
    "interest_rate_",
    "market_indices_",
]

CDS_PREFIX = "institutions_CDS_"


def split_macro_cds_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Identify macro columns and CDS columns in the combined dataset.
    """
    cols = df.columns
    macro_cols: List[str] = []
    cds_cols: List[str] = []

    for c in cols:
        if any(c.startswith(p) for p in MACRO_PREFIXES):
            macro_cols.append(c)
        elif c.startswith(CDS_PREFIX):
            cds_cols.append(c)

    return macro_cols, cds_cols


# -------------------------------------------------------------------
# Rolling feature construction
# -------------------------------------------------------------------

def build_time_varying_features(df_clean: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    For each month t >= window_months, compute:
        - network & correlation-level features from the past window_months
        - CDS stress indicators (mean level, change, dispersion)
        - macro snapshot at t

    Then augment with:
        - time derivatives of systemic indicators
        - lags of systemic and CDS features
        - macro differences
    """
    df = df_clean.copy()
    df = df.sort_index()

    window = cfg.window_months
    dates = df.index

    macro_cols, cds_cols = split_macro_cds_columns(df)

    records: List[Dict[str, float]] = []

    for end_idx in range(window - 1, len(dates)):
        t = dates[end_idx]
        window_df = df.iloc[end_idx - window + 1 : end_idx + 1]

        # 1) Network stats over the window
        net_stats = build_network_and_stats(window_df, cfg)

        # 2) CDS stress statistics
        cds_stats: Dict[str, float] = {}
        if cds_cols:
            cds_window = window_df[cds_cols]

            # Cross-sectional mean CDS at each time
            mean_cds_ts = cds_window.mean(axis=1)

            cds_stats["cds_mean_last"] = float(mean_cds_ts.iloc[-1])
            cds_stats["cds_mean_change_window"] = float(
                mean_cds_ts.iloc[-1] - mean_cds_ts.iloc[0]
            )

            # Cross-sectional dispersion at final time
            cds_stats["cds_dispersion_last"] = float(cds_window.iloc[-1].std())
        else:
            cds_stats["cds_mean_last"] = 0.0
            cds_stats["cds_mean_change_window"] = 0.0
            cds_stats["cds_dispersion_last"] = 0.0

        # 3) Macro snapshot at time t
        row_t = df.iloc[end_idx]
        macro_snapshot = {col: float(row_t[col]) for col in macro_cols}

        record: Dict[str, float] = {"date": t}
        record.update(net_stats)
        record.update(cds_stats)
        record.update(macro_snapshot)

        records.append(record)

    feat_df = pd.DataFrame(records).set_index("date").sort_index()

    # ---------------------------------------------------------------
    # Time-derivative features for systemic indicators
    # ---------------------------------------------------------------
    systemic_base = ["lambda_max", "density", "corr_entropy", "mean_abs_corr"]
    for col in systemic_base:
        if col in feat_df.columns:
            feat_df[f"{col}_diff1"] = feat_df[col].diff()

    # ---------------------------------------------------------------
    # Lags of systemic indicators & CDS stress
    # ---------------------------------------------------------------
    if cfg.add_lags:
        lag_targets = [
            "lambda_max",
            "density",
            "corr_entropy",
            "mean_abs_corr",
            "cds_mean_last",
            "cds_dispersion_last",
        ]
        for col in lag_targets:
            if col in feat_df.columns:
                for L in cfg.lags:
                    feat_df[f"{col}_lag{L}"] = feat_df[col].shift(L)

    # ---------------------------------------------------------------
    # Macro differences (1, 3-month changes, etc.)
    # ---------------------------------------------------------------
    if cfg.add_macro_diffs:
        for col in macro_cols:
            for L in cfg.macro_diff_lags:
                feat_df[f"{col}_chg{L}"] = feat_df[col].diff(L)

    print(f"[Features] Time-varying features built with shape: {feat_df.shape}")
    return feat_df
