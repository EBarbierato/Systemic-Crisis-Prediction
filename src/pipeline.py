# src/pipeline.py
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for scripts

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .networks import build_cds_network_stats



import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import zscore

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

from .config import Config


EXCEL_FILES = [
    "inflation_rate.xlsx",
    "interest_rate.xlsx",
    "unemployment_rate.xlsx",
    "market_indices.xlsx",
    "institutions_CDS.xlsx",
    "institutions_TP.xlsx",
    "institutions_Return.xlsx",
]


import warnings

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="Clustering large matrix with scipy. Installing `fastcluster` may give better performance."
)


# ---------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def entropy_normalized(values: np.ndarray) -> float:
    """Shannon entropy normalized to [0, 1]."""
    arr = np.asarray(values, dtype=float)
    arr = arr[arr > 0]
    if arr.size <= 1:
        return 0.0
    p = arr / arr.sum()
    h = -np.sum(p * np.log(p))
    return float(h / np.log(len(p)))


# ---------------------------------------------------------------------
# Loading & alignment
# ---------------------------------------------------------------------


def load_single_excel(
    path: str,
    date_col: str,
    monthly_align: str = "start",
    prefix: str | None = None,
) -> pd.DataFrame:
    df = pd.read_excel(path)
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in {path}")

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    if monthly_align == "start":
        df = df.resample("MS").last()
    elif monthly_align == "end":
        df = df.resample("M").last()
    else:
        raise ValueError("monthly_align must be 'start' or 'end'")

    if prefix is not None:
        df = df.add_prefix(prefix + "_")

    return df


def build_combined_dataframe(cfg: Config) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for fname in EXCEL_FILES:
        path = os.path.join(cfg.data_dir, fname)
        if not os.path.exists(path):
            print(f"[WARN] File not found, skipping: {path}")
            continue
        prefix = os.path.splitext(fname)[0]
        df = load_single_excel(
            path,
            date_col=cfg.date_column,
            monthly_align=cfg.monthly_align,
            prefix=prefix,
        )
        frames.append(df)

    if not frames:
        raise RuntimeError("No Excel files loaded – check data_dir and filenames.")

    combined = pd.concat(frames, axis=1, join="outer").sort_index()
    return combined


# ---------------------------------------------------------------------
# Cleaning & imputation
# ---------------------------------------------------------------------


def iqr_mask_numeric(df: pd.DataFrame, factor: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        s = df[col]
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        mask = (s < lower) | (s > upper)
        df.loc[mask, col] = np.nan
    return df


def iterative_impute(df: pd.DataFrame, random_state: int = 0) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    non_numeric = df.columns.difference(numeric_cols)

    imputer = IterativeImputer(random_state=random_state, sample_posterior=False)
    imputed = imputer.fit_transform(df[numeric_cols])
    df_numeric = pd.DataFrame(imputed, index=df.index, columns=numeric_cols)

    return pd.concat([df_numeric, df[non_numeric]], axis=1)[df.columns]


def clean_and_impute(combined: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Light cleaning for correlation and feature construction.

    IMPORTANT: we do NOT apply IterativeImputer here anymore, to avoid
    using future information when imputing early dates. Imputation is
    now performed inside the CV loop on the feature matrix only.
    """
    # 1) Mask outliers as NaN via IQR rule
    df = iqr_mask_numeric(combined)
    # 2) No global imputation here
    return df



# ---------------------------------------------------------------------
# Correlation matrices & networks
# ---------------------------------------------------------------------


def corr_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.select_dtypes(include=[np.number]).corr()


def build_corr_network(corr_df: pd.DataFrame, cutoff: float) -> nx.Graph:
    G = nx.Graph()
    cols = list(corr_df.columns)
    G.add_nodes_from(cols)
    n = len(cols)
    for i in range(n):
        for j in range(i + 1, n):
            rho = corr_df.iloc[i, j]
            if np.abs(rho) >= cutoff:
                G.add_edge(cols[i], cols[j], weight=float(rho))
    return G


def compute_node_centralities(G: nx.Graph) -> pd.DataFrame:
    if G.number_of_nodes() == 0:
        return pd.DataFrame(columns=["degree", "betweenness", "closeness", "eigenvector"])

    deg = nx.degree_centrality(G)
    btwn = nx.betweenness_centrality(G)
    clos = nx.closeness_centrality(G)

    try:
        eig = nx.eigenvector_centrality_numpy(G)
    except nx.NetworkXException:
        eig = nx.eigenvector_centrality(G, max_iter=2000, tol=1e-6)

    return pd.DataFrame(
        {
            "degree": pd.Series(deg),
            "betweenness": pd.Series(btwn),
            "closeness": pd.Series(clos),
            "eigenvector": pd.Series(eig),
        }
    )


def summarize_network(G: nx.Graph, cent: pd.DataFrame, corr_df: pd.DataFrame) -> Dict[str, float]:
    """System-level network and correlation statistics used as features."""
    stats: Dict[str, float] = {}

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    stats["n_nodes"] = float(n_nodes)
    stats["n_edges"] = float(n_edges)
    stats["density"] = float(nx.density(G)) if n_nodes > 1 else 0.0

    if n_nodes > 0 and n_edges > 0:
        # Giant component
        components = list(nx.connected_components(G))
        lcc = max(components, key=len)
        stats["giant_component_ratio"] = float(len(lcc) / n_nodes)

        G_lcc = G.subgraph(lcc).copy()
        stats["avg_clustering"] = float(nx.average_clustering(G_lcc))

        try:
            stats["avg_shortest_path_length"] = float(nx.average_shortest_path_length(G_lcc))
        except nx.NetworkXError:
            stats["avg_shortest_path_length"] = np.nan

        # Degree distribution entropy
        deg_vals = np.array([d for _, d in G.degree()], dtype=float)
        stats["degree_entropy"] = entropy_normalized(deg_vals)

    else:
        stats["giant_component_ratio"] = 0.0
        stats["avg_clustering"] = 0.0
        stats["avg_shortest_path_length"] = np.nan
        stats["degree_entropy"] = 0.0

    # Centrality summaries
    for col in cent.columns:
        s = cent[col]
        stats[f"{col}_mean"] = float(s.mean()) if not s.empty else 0.0
        stats[f"{col}_std"] = float(s.std()) if not s.empty else 0.0
        stats[f"{col}_max"] = float(s.max()) if not s.empty else 0.0
        stats[f"{col}_entropy"] = entropy_normalized(s.values) if not s.empty else 0.0

    # Correlation-matrix-level features
    corr_np = corr_df.to_numpy(dtype=float)
    n = corr_np.shape[0]
    if n > 1:
        # Clean numerics: replace NaNs and enforce symmetry
        corr_np = np.nan_to_num(corr_np, nan=0.0, posinf=0.0, neginf=0.0)
        corr_sym = 0.5 * (corr_np + corr_np.T)

        # Try to compute eigenvalues robustly
        try:
            eigs = np.linalg.eigvalsh(corr_sym)
        except np.linalg.LinAlgError:
            # Add tiny jitter on the diagonal and retry
            jitter = 1e-6 * np.eye(n)
            try:
                eigs = np.linalg.eigvalsh(corr_sym + jitter)
            except np.linalg.LinAlgError:
                # Ultimate fallback: use a flat spectrum to avoid crashing
                eigs = np.ones(n)

        eigs_sorted = np.sort(eigs)
        lam1 = float(eigs_sorted[-1])
        lam2 = float(eigs_sorted[-2]) if n >= 2 else lam1
        stats["lambda_max"] = lam1
        stats["lambda_2"] = lam2
        stats["lambda_gap"] = lam1 - lam2

        iu = np.triu_indices(n, k=1)
        offdiag = corr_sym[iu]
        stats["mean_abs_corr"] = float(np.mean(np.abs(offdiag)))
        stats["std_corr"] = float(np.std(offdiag))
        stats["corr_entropy"] = entropy_normalized(np.abs(offdiag))
    else:
        stats["lambda_max"] = 1.0
        stats["lambda_2"] = 1.0
        stats["lambda_gap"] = 0.0
        stats["mean_abs_corr"] = 0.0
        stats["std_corr"] = 0.0
        stats["corr_entropy"] = 0.0
    return stats


def build_time_varying_features(combined_clean: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    For each month t >= window_months, compute:
      - CDS-only network & correlation-level features from window [t-window+1, t]
      - CDS stress indicators (mean level, change, dispersion, tail risk)
      - macro & market snapshot at t
      - time derivatives and lags of some systemic indicators.

    No global imputation is done here. Within-window missing values for
    networks are handled inside build_cds_network_stats.
    """
    window = cfg.window_months
    dates = combined_clean.index
    records: List[Dict[str, float]] = []

    # Identify macro and CDS columns by prefix (as created by build_combined_dataframe)
    macro_cols = [c for c in combined_clean.columns if c.startswith("inflation_rate_")]
    macro_cols += [c for c in combined_clean.columns if c.startswith("unemployment_rate_")]
    macro_cols += [c for c in combined_clean.columns if c.startswith("interest_rate_")]
    macro_cols += [c for c in combined_clean.columns if c.startswith("market_indices_")]

    cds_cols = [c for c in combined_clean.columns if c.startswith("institutions_CDS")]

    for end_idx in range(window - 1, len(dates)):
        t = dates[end_idx]
        window_df = combined_clean.iloc[end_idx - window + 1 : end_idx + 1]

        # 1) CDS-only network statistics
        net_stats = build_cds_network_stats(
            window_df=window_df,
            cds_cols=cds_cols,
            corr_cutoff=cfg.edge_corr_cutoff,
        )

        # 2) CDS stress statistics (aggregated panel metrics)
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
            last_row = cds_window.iloc[-1]
            cds_stats["cds_dispersion_last"] = float(last_row.std())

            # Tail risk: 90th percentile of CDS cross-section at time t
            cds_stats["cds_tail_p90_last"] = float(last_row.quantile(0.90))
        else:
            cds_stats["cds_mean_last"] = 0.0
            cds_stats["cds_mean_change_window"] = 0.0
            cds_stats["cds_dispersion_last"] = 0.0
            cds_stats["cds_tail_p90_last"] = 0.0

        # 3) Macro/market snapshot at time t
        row_t = combined_clean.iloc[end_idx]
        macro_snapshot = {col: float(row_t[col]) for col in macro_cols}

        record: Dict[str, float] = {"date": t}
        record.update(net_stats)
        record.update(cds_stats)
        record.update(macro_snapshot)

        records.append(record)

    feat_df = pd.DataFrame(records).set_index("date").sort_index()

    # --- Time-derivative features for systemic indicators ---
    for base_col in ["lambda_max", "density", "corr_entropy", "mean_abs_corr"]:
        if base_col in feat_df.columns:
            feat_df[f"{base_col}_diff1"] = feat_df[base_col].diff()

    # --- Lags (can be controlled from cfg) ---
    if getattr(cfg, "add_lags", False):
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
                for L in getattr(cfg, "lags", [1, 3]):
                    feat_df[f"{col}_lag{L}"] = feat_df[col].shift(L)

    # --- Macro differences (optional) ---
    if getattr(cfg, "add_macro_diffs", False):
        for col in macro_cols:
            for L in getattr(cfg, "macro_diff_lags", [1, 3]):
                feat_df[f"{col}_chg{L}"] = feat_df[col].diff(L)

    print(f"[Features] Time-varying features built with shape: {feat_df.shape}")
    return feat_df




# ---------------------------------------------------------------------
# Crisis labels
# ---------------------------------------------------------------------


def select_crisis_index_column(combined_clean: pd.DataFrame, pattern: str) -> str:
    cols = [c for c in combined_clean.columns if pattern in c]
    if not cols:
        raise ValueError(
            f"No column found containing pattern '{pattern}'. "
            f"Available columns include: {combined_clean.columns[:10].tolist()}"
        )
    if len(cols) > 1:
        print(f"[WARN] Multiple columns match pattern '{pattern}', using first: {cols[0]}")
    return cols[0]


def build_market_crisis_labels(combined_clean: pd.DataFrame, cfg: Config) -> pd.Series:
    """
    Crisis definition with automatic fallback + regime smoothing.

    Primary rule:
        crisis_raw = 1 if
            3-month log return r3 is in the worst `crisis_return_quantile`
            and 6-month volatility vol6 is in the highest `crisis_vol_quantile`.

    If this produces too few positives (< 5% of months), we relax to:
        crisis_raw = 1 if r3 is in the worst max(q_ret * 2, 0.25) fraction
    and we drop the volatility filter.

    We then shift labels backward by `label_horizon_months` so that
    features at time t predict crisis at time t + horizon, and finally
    apply a short persistence filter to model crisis *regimes* rather
    than isolated months.
    """
    col = select_crisis_index_column(combined_clean, cfg.crisis_index_pattern)
    idx = combined_clean[col].dropna().sort_index()

    log_price = np.log(idx)
    r1 = log_price.diff()
    r3 = log_price.diff(3)          # approx 3-month log return
    vol6 = r1.rolling(6).std()      # 6-month realized volatility

    q_ret = cfg.crisis_return_quantile
    q_vol = cfg.crisis_vol_quantile

    thr_ret = r3.quantile(q_ret)
    thr_vol = vol6.quantile(q_vol)

    print(
        f"[Crisis] Primary rule: r3 <= {thr_ret:.4f} (q={q_ret:.2f}), "
        f"vol6 >= {thr_vol:.4f} (q={q_vol:.2f})."
    )

    primary = ((r3 <= thr_ret) & (vol6 >= thr_vol)).astype(int)
    primary_rate = primary.mean()
    print(f"[Crisis] Primary rule positive rate: {primary_rate:.3f}")

    # Fallback if too few positives (e.g. <5% of the months)
    min_rate = 0.05
    if primary_rate < min_rate:
        relaxed_q = min(q_ret * 2.0, 0.25)  # at most 25% worst months
        thr_ret_relaxed = r3.quantile(relaxed_q)
        print(
            f"[Crisis] Too few crises under primary rule. "
            f"Using relaxed rule: r3 <= {thr_ret_relaxed:.4f} (q={relaxed_q:.2f}), "
            f"no volatility filter."
        )
        crisis_raw = (r3 <= thr_ret_relaxed).astype(int)
    else:
        crisis_raw = primary

    # Shift backward so that label at t uses information from t + horizon
    crisis = crisis_raw.shift(-cfg.label_horizon_months)

    # Regime smoothing: once we enter crisis, keep the state for a short window.
    # This prevents isolated 0-1-0 blips and models crisis *regimes*.
    regime_window = 3  # months of persistence
    crisis_regime = crisis.rolling(window=regime_window, min_periods=1).max()

    crisis_regime.name = "crisis"
    print(
        f"[Crisis] Final positive rate after horizon shift and regime smoothing: "
        f"{crisis_regime.mean():.3f} (ignoring NaNs)."
    )
    return crisis_regime




# ---------------------------------------------------------------------
# Correlation heatmap (clustered)
# ---------------------------------------------------------------------


def plot_clustered_correlation(df: pd.DataFrame, cfg: Config) -> None:
    """
    Plot clustered correlation matrix safely.

    Ensures that:
      - correlation matrix is computed pairwise (minimizing NaNs),
      - any remaining NaNs/inf are replaced with 0,
      - clustering is skipped entirely if the matrix is not finite.
    """
    corr = df.select_dtypes(include=[np.number]).corr(method="pearson", min_periods=12)

    # Replace infinite values with NaN
    corr = corr.replace([np.inf, -np.inf], np.nan)

    # If too many NaNs, warn and skip clustering
    nan_ratio = corr.isna().mean().mean()
    if nan_ratio > 0.20:
        print(
            f"[WARNING] Correlation matrix contains {nan_ratio*100:.1f}% NaNs. "
            "Skipping clustered heatmap."
        )
        return

    # Replace remaining NaN correlations with zero
    corr = corr.fillna(0.0)

    # As a final safety check: must be fully finite
    if not np.isfinite(corr.values).all():
        print("[WARNING] Non-finite values remain in correlation matrix. Skipping.")
        return

    plt.figure()
    g = sns.clustermap(
        corr,
        cmap="coolwarm",
        center=0,
        linewidths=0.0,
        figsize=(12, 12),
        cbar_kws={"shrink": 0.5},
    )
    plt.title("Clustered Correlation Heatmap", fontsize=14)
    out_path = os.path.join(cfg.outdir, "correlation_heatmap_clustered.png")
    g.savefig(out_path, dpi=cfg.fig_dpi)
    plt.close()
    print(f"[Plot] clustered correlation heatmap saved to {out_path}")

