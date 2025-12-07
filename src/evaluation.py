# src/evaluation.py
"""
Evaluation utilities for crisis prediction.

Handles:
    - Summary tables
    - Comparative metric bar plots
    - Optional diagnostics:
        * Mean ROC curves over CV folds
        * Calibration (reliability) curves
        * Feature-importance stability plots
"""

from __future__ import annotations

import os
from typing import List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Metric summarization
# ---------------------------------------------------------------------


def save_results_table(results: List[Dict], outdir: str) -> None:
    """
    Save summary table of model performance to CSV.

    Parameters
    ----------
    results : list of dict
        Each dict should at least contain a "model" and "roc_auc" key.
    outdir : str
        Output directory.
    """
    if not results:
        print("[Evaluation] No results passed to save_results_table. Skipping.")
        return

    df = pd.DataFrame(results)
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "model_performance_summary.csv")
    df.to_csv(outpath, index=False)
    print(f"[Evaluation] Saved performance summary to {outpath}")


# ---------------------------------------------------------------------
# Model comparison plots
# ---------------------------------------------------------------------


def plot_auc_bar(results: List[Dict], outdir: str, dpi: int = 200) -> None:
    """
    Bar plot of mean ROC-AUC by model.

    Robust to:
        - None entries in results
        - Empty result list
    """
    # Filter out None and non-dict entries
    results = [r for r in results if isinstance(r, dict)]
    if not results:
        print("[Evaluation] No valid results to plot AUC bar. Skipping.")
        return

    # Extract model names and AUCs
    models = [r.get("model", f"model_{i}") for i, r in enumerate(results)]
    aucs = [r.get("roc_auc", np.nan) for r in results]
    x = np.arange(len(results))

    os.makedirs(outdir, exist_ok=True)

    plt.figure(figsize=(8, 4))
    plt.bar(x, aucs)
    for xi, hi in zip(x, aucs):
        if np.isfinite(hi):
            plt.text(xi, hi + 0.01, f"{hi:.2f}", ha="center", va="bottom")

    # Rotate labels by 30 degrees and right-align them for readability
    plt.xticks(x, models, rotation=30, ha="right")
    plt.ylabel("ROC-AUC (mean CV)")
    plt.ylim(0.0, 1.05)
    plt.title("Crisis Prediction – Tuned Models")
    plt.tight_layout()

    outpath = os.path.join(outdir, "model_comparison_auc_tuned.png")
    plt.savefig(outpath, dpi=dpi)
    plt.close()
    print(f"[Evaluation] Saved AUC bar plot to {outpath}")


# ---------------------------------------------------------------------
# Additional diagnostic plots (optional)
# ---------------------------------------------------------------------


def _check_results_available(results: List[Dict], required_keys: List[str]) -> bool:
    """
    Verify that at least one result has all required keys.

    Returns True if plotting is feasible, False otherwise.
    """
    if not results:
        print("[Evaluation] No results passed to plotting function. Skipping.")
        return False

    ok_any = any(all(k in r for k in required_keys) for r in results)
    if not ok_any:
        print(
            "[Evaluation] Cannot build this diagnostic plot yet. "
            f"None of the result dicts contain all keys: {required_keys}. "
            "Current models.py may not store the necessary per-fold data."
        )
        return False
    return True


def plot_mean_roc_cv(results: List[Dict], outdir: str, dpi: int = 150) -> None:
    """
    Mean ROC curve over CV folds for each model.

    Expected (optional) structure per result:
        r["roc_curves"] = list of dicts {"fpr": np.array, "tpr": np.array}
        r["roc_auc"]    = mean AUC (float)
    """
    if not _check_results_available(results, required_keys=["roc_curves"]):
        return

    os.makedirs(outdir, exist_ok=True)

    for r in results:
        if "roc_curves" not in r:
            continue

        model_name = r.get("model", "model")
        roc_curves = r["roc_curves"]

        if not roc_curves:
            print(f"[Evaluation] No ROC curves stored for {model_name}. Skipping.")
            continue

        grid = np.linspace(0, 1, 100)
        tprs = []

        for c in roc_curves:
            fpr = np.asarray(c["fpr"])
            tpr = np.asarray(c["tpr"])
            tpr_interp = np.interp(grid, fpr, tpr)
            tprs.append(tpr_interp)

        mean_tpr = np.mean(tprs, axis=0)
        std_tpr = np.std(tprs, axis=0)
        auc_mean = r.get("roc_auc", float("nan"))

        plt.figure(figsize=(6, 6))
        plt.plot(grid, mean_tpr, label=f"Mean ROC (AUC={auc_mean:.2f})")
        plt.fill_between(
            grid,
            np.maximum(mean_tpr - std_tpr, 0),
            np.minimum(mean_tpr + std_tpr, 1),
            alpha=0.2,
        )
        plt.plot([0, 1], [0, 1], "k--", lw=1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{model_name} – Mean ROC over CV folds")
        plt.legend(loc="lower right")
        plt.tight_layout()

        fname = f"roc_mean_cv_{model_name.lower().replace(' ', '_')}.png"
        outpath = os.path.join(outdir, fname)
        plt.savefig(outpath, dpi=dpi)
        plt.close()
        print(f"[Evaluation] Saved mean ROC for {model_name} to {outpath}")


def plot_calibration_curves(results: List[Dict], outdir: str, dpi: int = 150) -> None:
    """
    Reliability (calibration) curves for each model.

    Expected (optional) keys per result:
        r["y_true_all"]  : 1D array of true labels across folds
        r["y_score_all"] : 1D array of predicted probabilities across folds
    """
    if not _check_results_available(results, required_keys=["y_true_all", "y_score_all"]):
        return

    from sklearn.calibration import calibration_curve

    os.makedirs(outdir, exist_ok=True)

    for r in results:
        if "y_true_all" not in r or "y_score_all" not in r:
            continue

        model_name = r.get("model", "model")
        y_true = np.asarray(r["y_true_all"])
        y_score = np.asarray(r["y_score_all"])

        if y_true.size == 0:
            print(f"[Evaluation] Empty data for calibration of {model_name}. Skipping.")
            continue

        prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=10)

        plt.figure(figsize=(6, 6))
        plt.plot(prob_pred, prob_true, marker="o", label="Empirical")
        plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        plt.xlabel("Predicted probability")
        plt.ylabel("Observed frequency")
        plt.title(f"{model_name} – Calibration curve")
        plt.legend(loc="upper left")
        plt.tight_layout()

        fname = f"calibration_{model_name.lower().replace(' ', '_')}.png"
        outpath = os.path.join(outdir, fname)
        plt.savefig(outpath, dpi=dpi)
        plt.close()
        print(f"[Evaluation] Saved calibration curve for {model_name} to {outpath}")


def plot_feature_importance_stability(
    results: List[Dict], outdir: str, dpi: int = 150
) -> None:
    """
    Feature-importance stability plot.

    Expected (optional) keys per result:
        r["feature_importances_mean"] : 1D array of mean importance
        r["feature_importances_std"]  : 1D array of std-dev across folds
        r["feature_names"]            : list of feature names
    """
    if not _check_results_available(
        results,
        required_keys=["feature_importances_mean", "feature_names"],
    ):
        return

    os.makedirs(outdir, exist_ok=True)

    for r in results:
        if "feature_importances_mean" not in r or "feature_names" not in r:
            continue

        model_name = r.get("model", "model")
        imp_mean = np.asarray(r["feature_importances_mean"])
        feat_names = list(r["feature_names"])
        imp_std = np.asarray(r.get("feature_importances_std", np.zeros_like(imp_mean)))

        if imp_mean.size == 0:
            print(f"[Evaluation] No feature importances for {model_name}. Skipping.")
            continue

        # Take top-20 by mean importance
        idx = np.argsort(imp_mean)[::-1][:20]
        imp_mean_top = imp_mean[idx]
        imp_std_top = imp_std[idx]
        names_top = [feat_names[i] for i in idx]

        y_pos = np.arange(len(names_top))

        plt.figure(figsize=(8, 6))
        plt.barh(y_pos, imp_mean_top, xerr=imp_std_top, align="center")
        plt.yticks(y_pos, names_top)
        plt.gca().invert_yaxis()
        plt.xlabel("Importance (mean ± std)")
        plt.title(f"{model_name} – Top-20 feature importance stability")
        plt.tight_layout()

        fname = f"feature_importance_stability_{model_name.lower().replace(' ', '_')}.png"
        outpath = os.path.join(outdir, fname)
        plt.savefig(outpath, dpi=dpi)
        plt.close()
        print(f"[Evaluation] Saved feature-importance stability for {model_name} to {outpath}")
