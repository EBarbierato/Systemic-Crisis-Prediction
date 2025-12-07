# src/interpretability.py

import os
import argparse

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import GradientBoostingClassifier

from src.config import Config
from src.models import prepare_dataset_for_prediction


def compute_shap_for_model(model, X: pd.DataFrame, model_name: str,
                           outdir: str, max_samples: int = 200) -> None:
    """
    Compute SHAP values and save standard plots for a fitted model.

    Parameters
    ----------
    model : fitted sklearn estimator
        e.g. GradientBoostingClassifier, RandomForestClassifier, LogisticRegression, ...
    X : pandas.DataFrame
        Feature matrix used for the final training / refit (numeric, after preprocessing).
    model_name : str
        Name used in plot titles and filenames.
    outdir : str
        Directory where PNGs will be saved.
    max_samples : int
        Subsample size for SHAP computation (to keep it fast).
    """
    os.makedirs(outdir, exist_ok=True)

    # Subsample for SHAP to keep runtime reasonable
    if len(X) > max_samples:
        X_sample = X.sample(n=max_samples, random_state=42)
    else:
        X_sample = X.copy()

    feature_names = X_sample.columns.tolist()

    # Decide which explainer to use
    cls_name = model.__class__.__name__
    is_tree_model = (
        "RandomForest" in cls_name
        or "GradientBoosting" in cls_name
        or "XGB" in cls_name
        or "CatBoost" in cls_name
    )

    if is_tree_model:
        # For tree models SHAP has a fast exact explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        # For binary classification, shap_values can be a list
        # [values_for_class0, values_for_class1]; we use class 1.
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

    else:
        # Generic / linear models
        background = X_sample.sample(
            n=min(100, len(X_sample)),
            random_state=0
        )
        explainer = shap.LinearExplainer(model, background)
        shap_values = explainer(X_sample).values

    # ---------- Plot 1: SHAP summary bar (global importance) ----------
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
    )
    plt.title(f"{model_name} – SHAP global importance")
    plt.tight_layout()
    fname_bar = os.path.join(
        outdir, f"shap_{model_name.lower().replace(' ', '_')}_bar.png"
    )
    plt.savefig(fname_bar, dpi=300)
    plt.close()

    # ---------- Plot 2: SHAP summary beeswarm ----------
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        show=False,
    )
    plt.title(f"{model_name} – SHAP beeswarm")
    plt.tight_layout()
    fname_bee = os.path.join(
        outdir, f"shap_{model_name.lower().replace(' ', '_')}_beeswarm.png"
    )
    plt.savefig(fname_bee, dpi=300)
    plt.close()

    # ---------- Plot 3: SHAP dependence plot for top feature ----------
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_idx = int(np.argsort(-mean_abs_shap)[0])
    top_feature = feature_names[top_idx]

    plt.figure(figsize=(8, 6))
    shap.dependence_plot(
        top_feature,
        shap_values,
        X_sample,
        feature_names=feature_names,
        interaction_index=None,
        show=False,
    )
    plt.title(f"{model_name} – SHAP dependence for {top_feature}")
    plt.tight_layout()
    fname_dep = os.path.join(
        outdir,
        f"shap_{model_name.lower().replace(' ', '_')}_dependence_{top_feature}.png",
    )
    plt.savefig(fname_dep, dpi=300)
    plt.close()

    print(f"[SHAP] Saved plots for {model_name}:")
    print(f"       {fname_bar}")
    print(f"       {fname_bee}")
    print(f"       {fname_dep}")


def train_final_gb_for_shap(cfg: Config):
    """
    1. Rebuild X, y with the same feature engineering as in the main experiment.
    2. Keep only numeric columns.
    3. Drop columns with all NaNs (as in CV).
    4. Impute missing values with IterativeImputer.
    5. Fit a Gradient Boosting model on the full dataset.

    Returns
    -------
    X_processed : pandas.DataFrame
        Preprocessed feature matrix (after imputation).
    model : GradientBoostingClassifier
        Fitted model on the full dataset.
    """
    # --- Step 1: full dataset with engineered features ---
    X_raw, y = prepare_dataset_for_prediction(cfg)

    # Keep only numeric columns
    X_num = X_raw.select_dtypes(include=[np.number]).copy()

    # Drop columns with all NaNs (same spirit as CV training)
    col_has_data = ~np.isnan(X_num.values).all(axis=0)
    if not col_has_data.all():
        dropped_cols = X_num.columns[~col_has_data].tolist()
        print(f"[SHAP] Dropping columns with no data: {dropped_cols}")
        X_num = X_num.loc[:, col_has_data]

    # --- Step 2: imputation (no scaling needed for tree models) ---
    imputer = IterativeImputer(
        random_state=getattr(cfg, "random_state", 42),
        sample_posterior=False,
        max_iter=20,
    )
    X_imp = imputer.fit_transform(X_num)

    X_imp_df = pd.DataFrame(X_imp, columns=X_num.columns)

    # --- Step 3: fit the final Gradient Boosting model ---
    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=getattr(cfg, "random_state", 42),
    )
    gb.fit(X_imp_df.values, y.values.ravel())

    return X_imp_df, gb


def main(data_dir: str, outdir: str):
    """
    Train the final Gradient Boosting model on the full dataset
    and generate SHAP plots.
    """
    cfg = Config(data_dir=data_dir, outdir=outdir)

    shap_dir = os.path.join(cfg.outdir, "shap")
    os.makedirs(shap_dir, exist_ok=True)

    X_processed, gb_model = train_final_gb_for_shap(cfg)

    compute_shap_for_model(
        model=gb_model,
        X=X_processed,
        model_name="Gradient Boosting",
        outdir=shap_dir,
        max_samples=150,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SHAP interpretability for crisis prediction models."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing the input data (same as main.py).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="outputs_crisis_prediction",
        help="Output directory (same as main.py).",
    )
    args = parser.parse_args()

    main(data_dir=args.data_dir, outdir=args.outdir)
