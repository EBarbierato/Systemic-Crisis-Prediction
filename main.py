# main.py
"""
Main entry point for crisis prediction pipeline.
"""

from __future__ import annotations
import argparse
import os

from src.config import Config
from src.models import run_experiment
from src.evaluation import (
    save_results_table,
    plot_auc_bar,
    plot_mean_roc_cv,
    plot_calibration_curves,
    plot_feature_importance_stability,
)

from src.interpretability import placeholder


# ---------------------------------------------------------------------
# Parse CLI arguments
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Crisis Prediction Pipeline")

    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--outdir", type=str, required=True)

    parser.add_argument("--window-months", type=int, default=24)
    parser.add_argument("--edge-cutoff", type=float, default=0.5)

    parser.add_argument("--crisis-index-pattern", type=str, default="S&P 500")
    parser.add_argument("--crisis-return-quantile", type=float, default=0.10)
    parser.add_argument("--crisis-vol-quantile", type=float, default=0.90)
    parser.add_argument("--label-horizon", type=int, default=3)

    return parser.parse_args()


# ---------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    cfg = Config(
        data_dir=args.data_dir,
        outdir=args.outdir,
        window_months=args.window_months,
        edge_corr_cutoff=args.edge_cutoff,
        crisis_index_pattern=args.crisis_index_pattern,
        crisis_return_quantile=args.crisis_return_quantile,
        crisis_vol_quantile=args.crisis_vol_quantile,
        label_horizon_months=args.label_horizon,
    )

    # 1. Run the full experiment
    results = run_experiment(cfg)
    results = [r for r in results if r is not None]  # defensive

    # 2. Save evaluation artifacts
    save_results_table(results, cfg.outdir)
    plot_auc_bar(results, cfg.outdir, dpi=cfg.fig_dpi)

    # 3. Additional diagnostic plots
    plot_mean_roc_cv(results, cfg.outdir, dpi=cfg.fig_dpi)
    plot_calibration_curves(results, cfg.outdir, dpi=cfg.fig_dpi)
    plot_feature_importance_stability(results, cfg.outdir, dpi=cfg.fig_dpi)

    # 4. Interpretability – placeholder for now
    placeholder()

    print(f"[Main] Pipeline complete. Outputs saved in {cfg.outdir}")


if __name__ == "__main__":
    main()


