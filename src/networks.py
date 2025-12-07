# src/networks.py
from __future__ import annotations
from typing import Dict, List

import numpy as np
import pandas as pd
import networkx as nx

from src.config import Config


def entropy_normalized(values: np.ndarray) -> float:
    """
    Shannon entropy normalized to [0, 1].
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    arr = arr[arr > 0]

    if arr.size <= 1:
        return 0.0

    p = arr / arr.sum()
    h = -np.sum(p * np.log(p))
    return float(h / np.log(len(p)))


def build_cds_network_stats(
    window_df: pd.DataFrame,
    cds_cols: List[str],
    corr_cutoff: float,
) -> Dict[str, float]:
    """
    Backwards-compatible wrapper used by pipeline.py.

    Directly calls the internal `_build_cds_network_stats` with the
    provided CDS columns and cutoff.
    """
    return _build_cds_network_stats(
        window_df=window_df,
        cds_cols=cds_cols,
        corr_cutoff=corr_cutoff,
    )



def _build_cds_network_stats(
    window_df: pd.DataFrame,
    cds_cols: List[str],
    corr_cutoff: float,
) -> Dict[str, float]:
    """
    Internal helper: build a correlation network using CDS columns only
    and compute network- and matrix-level systemic indicators.

    If there are fewer than 2 CDS columns, returns safe defaults.
    """
    # If no CDS columns, return defaults
    if not cds_cols:
        return {
            "n_nodes": 0.0,
            "n_edges": 0.0,
            "density": 0.0,
            "giant_component_ratio": 0.0,
            "avg_clustering": np.nan,
            "avg_shortest_path_length": np.nan,
            "degree_entropy": 0.0,
            "lambda_max": 1.0,
            "lambda_2": 1.0,
            "lambda_gap": 0.0,
            "spectral_fragility": 1.0,
            "mean_abs_corr": 0.0,
            "std_corr": 0.0,
            "corr_entropy": 0.0,
        }

    X = window_df[cds_cols].select_dtypes(include=[np.number]).copy()

    # Drop all-NaN columns within the window
    all_nan_cols = X.columns[X.isna().all()]
    if len(all_nan_cols) > 0:
        X = X.drop(columns=all_nan_cols)

    n_vars = X.shape[1]
    if n_vars < 2:
        return {
            "n_nodes": float(n_vars),
            "n_edges": 0.0,
            "density": 0.0,
            "giant_component_ratio": 0.0,
            "avg_clustering": np.nan,
            "avg_shortest_path_length": np.nan,
            "degree_entropy": 0.0,
            "lambda_max": 1.0,
            "lambda_2": 1.0,
            "lambda_gap": 0.0,
            "spectral_fragility": 1.0,
            "mean_abs_corr": 0.0,
            "std_corr": 0.0,
            "corr_entropy": 0.0,
        }

    # Fill NaNs within-window with column means (no leakage beyond window)
    X = X.fillna(X.mean())

    # Correlation matrix
    corr = X.corr(method="pearson", min_periods=3)
    corr = corr.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    corr_np = corr.values.astype(float)
    corr_sym = 0.5 * (corr_np + corr_np.T)
    corr_sym = np.nan_to_num(corr_sym, nan=0.0, posinf=0.0, neginf=0.0)

    corr = pd.DataFrame(corr_sym, index=corr.index, columns=corr.columns)

    # Build graph from |corr| >= cutoff
    G = nx.Graph()
    cols = list(corr.columns)
    G.add_nodes_from(cols)

    n = corr_sym.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            rho = corr_sym[i, j]
            if abs(rho) >= corr_cutoff:
                G.add_edge(cols[i], cols[j], weight=float(rho))

    stats: Dict[str, float] = {}
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    stats["n_nodes"] = float(n_nodes)
    stats["n_edges"] = float(n_edges)
    stats["density"] = float(nx.density(G)) if n_nodes > 1 else 0.0

    # Graph-level measures
    if n_nodes > 0 and n_edges > 0:
        components = list(nx.connected_components(G))
        lcc = max(components, key=len)
        G_lcc = G.subgraph(lcc).copy()

        stats["giant_component_ratio"] = float(len(lcc) / n_nodes)

        try:
            stats["avg_clustering"] = float(nx.average_clustering(G_lcc))
        except Exception:
            stats["avg_clustering"] = np.nan

        try:
            stats["avg_shortest_path_length"] = float(
                nx.average_shortest_path_length(G_lcc)
            )
        except Exception:
            stats["avg_shortest_path_length"] = np.nan

        deg_vals = np.array([d for _, d in G_lcc.degree()], dtype=float)
        stats["degree_entropy"] = entropy_normalized(deg_vals)
    else:
        stats["giant_component_ratio"] = 0.0
        stats["avg_clustering"] = np.nan
        stats["avg_shortest_path_length"] = np.nan
        stats["degree_entropy"] = 0.0

    # Matrix-level measures
    if n > 1:
        try:
            eigs = np.linalg.eigvalsh(corr_sym)
        except np.linalg.LinAlgError:
            jitter = 1e-6 * np.eye(n)
            try:
                eigs = np.linalg.eigvalsh(corr_sym + jitter)
            except np.linalg.LinAlgError:
                eigs = np.ones(n)

        eigs_sorted = np.sort(eigs)
        lam1 = float(eigs_sorted[-1])
        lam2 = float(eigs_sorted[-2]) if n >= 2 else lam1

        stats["lambda_max"] = lam1
        stats["lambda_2"] = lam2
        stats["lambda_gap"] = lam1 - lam2
        stats["spectral_fragility"] = lam1 / max(lam2, 1e-6)

        iu = np.triu_indices(n, k=1)
        offdiag = corr_sym[iu]
        abs_offdiag = np.abs(offdiag)

        stats["mean_abs_corr"] = float(np.mean(abs_offdiag))
        stats["std_corr"] = float(np.std(offdiag))
        stats["corr_entropy"] = entropy_normalized(abs_offdiag)
    else:
        stats["lambda_max"] = 1.0
        stats["lambda_2"] = 1.0
        stats["lambda_gap"] = 0.0
        stats["spectral_fragility"] = 1.0
        stats["mean_abs_corr"] = 0.0
        stats["std_corr"] = 0.0
        stats["corr_entropy"] = 0.0

    return stats


def build_network_and_stats(window_df: pd.DataFrame, cfg: Config) -> Dict[str, float]:
    """
    Public API used by features.py.

    Builds a CDS-only correlation network from the rolling window and
    returns systemic indicators. The CDS columns are detected by prefix
    'institutions_CDS'.
    """
    cds_cols = [c for c in window_df.columns if c.startswith("institutions_CDS")]
    return _build_cds_network_stats(
        window_df=window_df,
        cds_cols=cds_cols,
        corr_cutoff=cfg.edge_corr_cutoff,
    )
