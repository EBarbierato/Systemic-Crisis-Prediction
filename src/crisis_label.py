# src/crisis_label.py
"""
Robust crisis labeling utilities.

This module defines a multi-signal crisis identification procedure:
    - Return quantile crashes
    - Volatility quantile spikes
    - Drawdowns
    - Composite crisis indicators
    - Automatic fallback if positives are too few
    - Horizon shifting
    - Regime smoothing

The goal is to create crisis labels that capture true systemic 
stress regimes, not isolated month-to-month noise.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, Tuple

from src.config import Config


# ---------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------

def _get_price_series(df: pd.DataFrame, pattern: str) -> pd.Series:
    """
    Identify the price index column from the combined dataset.
    """
    matches = [c for c in df.columns if pattern in c]
    if len(matches) == 0:
        raise ValueError(
            f"No column found containing '{pattern}'. "
            f"Available columns include (head): {df.columns[:10].tolist()}"
        )
    if len(matches) > 1:
        print(f"[Crisis] WARNING: multiple columns match '{pattern}', using first: {matches[0]}")
    return df[matches[0]].dropna().sort_index()


def rolling_drawdown(prices: pd.Series) -> pd.Series:
    """
    Compute rolling drawdown: (current - max_to_date) / max_to_date.
    """
    cummax = prices.cummax()
    dd = (prices - cummax) / cummax
    return dd


# ---------------------------------------------------------------
# Multi-signal raw crisis detectors
# ---------------------------------------------------------------

def compute_crisis_signals(price: pd.Series) -> Dict[str, pd.Series]:
    """
    Compute all crisis signals:
        - 1-month, 3-month returns
        - 6-month realized volatility
        - rolling drawdown
    """
    logp = np.log(price)

    r1 = logp.diff(1)
    r3 = logp.diff(3)
    r6 = logp.diff(6)

    vol6 = r1.rolling(6).std()

    dd = rolling_drawdown(price)

    return {
        "r1": r1,
        "r3": r3,
        "r6": r6,
        "vol6": vol6,
        "drawdown": dd,
    }


# ---------------------------------------------------------------
# Crisis rule construction
# ---------------------------------------------------------------

def build_raw_crisis_labels(
    signals: Dict[str, pd.Series],
    cfg: Config
) -> pd.Series:
    """
    Primary composite rule:
        crisis_raw = 1 if:
            3M return <= q_ret and 6M vol >= q_vol
        OR
            drawdown <= drawdown_threshold

    If too few positives: fallback to relaxed rule based only on returns.

    Returns a raw (unsmoothed, unshifted) crisis indicator.
    """

    r3 = signals["r3"]
    vol6 = signals["vol6"]
    dd = signals["drawdown"]

    q_ret = cfg.crisis_return_quantile
    q_vol = cfg.crisis_vol_quantile

    thr_ret = r3.quantile(q_ret)
    thr_vol = vol6.quantile(q_vol)
    thr_dd = dd.quantile(cfg.drawdown_quantile)


    print(
        f"[Crisis] Primary rule:\n"
        f"   r3 <= {thr_ret:.4f} (q={q_ret:.2f}),\n"
        f"   vol6 >= {thr_vol:.4f} (q={q_vol:.2f}),\n"
        f"   drawdown <= {thr_dd:.3f}"
    )

    cond_rv = (r3 <= thr_ret) & (vol6 >= thr_vol)
    cond_dd = (dd <= thr_dd)

    crisis_primary = ((cond_rv) | (cond_dd)).astype(int)
    rate_primary = crisis_primary.mean()
    print(f"[Crisis] Primary rule positive rate: {rate_primary:.3f}")

    # Too few positives? fallback
    min_rate = cfg.crisis_min_positive_rate  # e.g. 0.05

    if rate_primary < min_rate:
        relaxed_q = min(q_ret * 2, 0.25)
        thr_ret_relaxed = r3.quantile(relaxed_q)
        print(
            f"[Crisis] Too few positives; fallback rule:\n"
            f"   r3 <= {thr_ret_relaxed:.4f} (q={relaxed_q:.2f})\n"
            f"   (vol and drawdown filters removed)"
        )
        crisis_raw = (r3 <= thr_ret_relaxed).astype(int)
    else:
        crisis_raw = crisis_primary

    return crisis_raw


# ---------------------------------------------------------------
# Regime smoothing & horizon shifting
# ---------------------------------------------------------------

def smooth_and_shift_crisis(
    crisis_raw: pd.Series,
    cfg: Config
) -> pd.Series:
    """
    Apply:
        1) Horizon shift (labels moved backward by H months)
        2) Crisis regime smoothing: rolling max over smoothing window
    """
    # 1. shift
    H = cfg.label_horizon_months
    crisis_shifted = crisis_raw.shift(-H)

    # 2. smoothing
    W = cfg.crisis_regime_window  # e.g. 3 months
    crisis_smoothed = crisis_shifted.rolling(W, min_periods=1).max()

    crisis_final = crisis_smoothed.rename("crisis")
    final_rate = crisis_final.mean()
    print(
        f"[Crisis] Final positive rate after horizon shift and smoothing: "
        f"{final_rate:.3f}"
    )
    return crisis_final


# ---------------------------------------------------------------
# Full label builder
# ---------------------------------------------------------------

def build_crisis_labels(df, cfg) -> pd.Series:
    """
    Compute robust crisis labels with:
        - multiple signals
        - composite rule
        - fallback rule
        - smoothing
        - horizon shift
    """
    price = _get_price_series(df, cfg.crisis_index_pattern)

    signals = compute_crisis_signals(price)

    raw = build_raw_crisis_labels(signals, cfg)

    crisis = smooth_and_shift_crisis(raw, cfg)

    return crisis
