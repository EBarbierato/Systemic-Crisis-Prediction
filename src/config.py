# src/config.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # ------------------------------------------------------------------
    # Core paths
    # ------------------------------------------------------------------
    data_dir: str
    outdir: str

    # ------------------------------------------------------------------
    # Rolling-window & network parameters
    # ------------------------------------------------------------------
    window_months: int = 24
    # Correlation cutoff for building edges in CDS network
    edge_corr_cutoff: float = 0.5

    # ------------------------------------------------------------------
    # Crisis label parameters
    # ------------------------------------------------------------------
    crisis_index_pattern: str = "S&P 500 COMPOSITE - PRICE INDEX"
    crisis_return_quantile: float = 0.10   # worst q of 3-month returns
    crisis_vol_quantile: float = 0.90      # highest q of 6-month vol
    label_horizon_months: int = 3          # features at t predict crisis at t+h

    # ------------------------------------------------------------------
    # Data handling
    # ------------------------------------------------------------------
    # Name of the date column in the Excel files

    date_column: str = "date"
    # How to align to months: "start" -> MS, "end" -> M
    monthly_align: str = "start"

    # ------------------------------------------------------------------
    # CV & randomness
    # ------------------------------------------------------------------
    random_state: int = 0
    n_splits_cv: int = 4
    min_train_fraction_cv: float = 0.5

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------
    fig_dpi: int = 200

    # ------------------------------------------------------------------
    # Optional feature engineering toggles
    # ------------------------------------------------------------------
    # If True, add lags of selected systemic indicators
    add_lags: bool = False
    lags: List[int] = field(default_factory=lambda: [1, 3])

    # If True, add differences of macro series
    add_macro_diffs: bool = False
    macro_diff_lags: List[int] = field(default_factory=lambda: [1, 3])

    # ------------------------------------------------------------------
    # Backwards compatibility helper (if older code used edge_cutoff)
    # ------------------------------------------------------------------
    def __post_init__(self):
        # Some older versions might still pass edge_cutoff instead of edge_corr_cutoff.
        # If that happens, you can add an attribute dynamically before instantiating
        # or modify main.py, but this hook is here for future extensions.
        pass
