import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Avoid Tkinter issues in script mode
import matplotlib.pyplot as plt
from src.transformers import FoldWisePCA

from sklearn.base import clone
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

import warnings
from sklearn.exceptions import ConvergenceWarning


from src.config import Config
from src.pipeline import (
    build_combined_dataframe,
    clean_and_impute,
    build_time_varying_features,
    build_market_crisis_labels,
    plot_clustered_correlation,
)

from sklearn.calibration import calibration_curve

MACRO_PREFIXES = [
    "inflation_rate",
    "unemployment_rate",
    "interest_rate",
    "market_indices",
]


def _is_macro_column(col: str) -> bool:
    """Return True if this feature column is a macro / market variable."""
    return any(col.startswith(p) for p in MACRO_PREFIXES)

# =====================================================================
# 1. DATASET PREPARATION
# =====================================================================

def prepare_dataset_for_prediction(cfg: Config):
    """
    Full data pipeline:
        1. Load raw Excel files (macro, market, CDS, returns, TP)
        2. Basic cleaning (outlier masking only — no global imputation)
        3. Clustered correlation heatmap for exploratory analysis
        4. Build rolling-window systemic features from pipeline.build_time_varying_features
        5. Build market crisis labels from pipeline.build_market_crisis_labels
        6. Align features and labels, drop rows without labels
    """
    combined = build_combined_dataframe(cfg)
    combined_clean = clean_and_impute(combined, cfg)

    # Optional visualization (will skip if matrix too NaN-heavy)
    plot_clustered_correlation(combined_clean, cfg)

    # Systemic + macro features
    X_features = build_time_varying_features(combined_clean, cfg)

    # Crisis labels on the selected market index
    y_crisis = build_market_crisis_labels(combined_clean, cfg)

    # Align and drop rows without labels
    df = X_features.join(y_crisis, how="inner").dropna(subset=["crisis"])

    y_final = df["crisis"].astype(int)
    X_final = df.drop(columns=["crisis"])

    print(f"[Data] Final feature matrix shape: {X_final.shape}")
    print(
        f"[Data] Crisis positives: {y_final.sum()} / {len(y_final)} "
        f"({100 * y_final.mean():.2f}% of samples)"
    )
    return X_final, y_final


# =====================================================================
# 2. EXPANDING-WINDOW TIME SERIES CV
# =====================================================================

def build_time_series_splits(n_samples, n_splits, min_train_fraction):
    """
    Expanding window CV:
        fold 1: train [0 : t1], test [t1 : t2]
        fold 2: train [0 : t2], test [t2 : t3]
        ...
    """
    min_train = int(n_samples * min_train_fraction)
    split_points = np.linspace(min_train, n_samples, n_splits + 1, dtype=int)

    splits = []
    for i in range(n_splits):
        train_end = split_points[i]
        test_end = split_points[i + 1]
        if train_end >= test_end:
            continue
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(train_end, test_end)
        splits.append((train_idx, test_idx))

    return splits


# =====================================================================
# 3. EVALUATION (LEAKAGE-FREE PER FOLD)
# =====================================================================


def evaluate_model_cv(name, base_model, X, y, splits, cfg):
    """
    Evaluate model using expanding-window CV.

    For each fold:
        - Drop columns that are all-NaN in the training fold
        - Fit IterativeImputer on X_train, transform train/test (no leakage)
        - Fit PCA on TRAIN macro variables only (via FoldWisePCA), transform train/test
        - Augment features with macro PC1
        - Fit StandardScaler on train, transform train/test
        - Fit model, compute metrics and store per-fold diagnostics
    """
    from .transformers import FoldWisePCA  # local import to avoid circularity

    metrics_list = []
    fold_fprs = []
    fold_tprs = []
    fold_aucs = []
    fold_y_true = []
    fold_probs = []
    fold_importances = []
    fold_feature_names = []

    for fold_i, (train_idx, test_idx) in enumerate(splits):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # If test fold has only one class, skip (AUC undefined)
        if y_test.nunique() < 2:
            print(f"[CV][{name}] Fold {fold_i}: y_test has only one class. Skipping.")
            continue

        # --------------------------------------------------
        # 1) Drop columns with no data in this training fold
        # --------------------------------------------------
        X_train_np = X_train.to_numpy(dtype=float)
        X_test_np = X_test.to_numpy(dtype=float)

        col_has_data = ~np.isnan(X_train_np).all(axis=0)
        if not col_has_data.all():
            dropped_cols = X.columns[~col_has_data].tolist()
            print(
                f"[CV][{name}] Fold {fold_i}: dropping columns with no data: "
                f"{dropped_cols}"
            )
            X_train_np = X_train_np[:, col_has_data]
            X_test_np = X_test_np[:, col_has_data]
            fold_cols = X.columns[col_has_data]
        else:
            fold_cols = X.columns

        # --------------------------------------------------
        # 2) Imputation (fold-wise; suppress convergence warnings)
        # --------------------------------------------------
        imputer = IterativeImputer(
            random_state=cfg.random_state,
            sample_posterior=False,
            max_iter=20,   # a bit more than default, but not too heavy
        )

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=ConvergenceWarning,
                message="\\[IterativeImputer\\] Early stopping criterion not reached.",
            )
            X_train_imp = imputer.fit_transform(X_train_np)
            X_test_imp = imputer.transform(X_test_np)

        # --------------------------------------------------
        # 3) Fold-wise PCA on macro variables (from current fold cols)
        # --------------------------------------------------
        macro_cols = [c for c in fold_cols if _is_macro_column(c)]
        if macro_cols:
            macro_idx = [fold_cols.get_loc(c) for c in macro_cols]
            train_macro = X_train_imp[:, macro_idx]
            test_macro = X_test_imp[:, macro_idx]

            pca_model = FoldWisePCA()
            pca_model.fit(train_macro)
            pc1_train = pca_model.transform(train_macro)
            pc1_test = pca_model.transform(test_macro)
        else:
            pc1_train = np.zeros(X_train_imp.shape[0])
            pc1_test = np.zeros(X_test_imp.shape[0])

        # --------------------------------------------------
        # 4) Augment features with macro PC1
        # --------------------------------------------------
        X_train_aug = np.column_stack([X_train_imp, pc1_train])
        X_test_aug = np.column_stack([X_test_imp, pc1_test])

        # --------------------------------------------------
        # 5) Scaling (fit on train only)
        # --------------------------------------------------
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_aug)
        X_test_scaled = scaler.transform(X_test_aug)

        # --------------------------------------------------
        # 6) Model fit & predict
        # --------------------------------------------------
        model = clone(base_model)
        model.fit(X_train_scaled, y_train)

        prob_test = model.predict_proba(X_test_scaled)[:, 1]
        pred_test = (prob_test >= 0.5).astype(int)

        # --------------------------------------------------
        # 7) Metrics
        # --------------------------------------------------
        try:
            auc = roc_auc_score(y_test, prob_test)
            fpr, tpr, _ = roc_curve(y_test, prob_test)
            fold_fprs.append(fpr)
            fold_tprs.append(tpr)
            fold_aucs.append(auc)
            fold_y_true.append(y_test.to_numpy())
            fold_probs.append(prob_test)
        except Exception:
            auc = np.nan

        acc = accuracy_score(y_test, pred_test)
        prec = precision_score(y_test, pred_test, zero_division=0)
        rec = recall_score(y_test, pred_test, zero_division=0)
        f1 = f1_score(y_test, pred_test, zero_division=0)

        metrics_list.append(
            {
                "roc_auc": auc,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
        )

        # --------------------------------------------------
        # 8) Approximate feature importance (logit coefficients)
        # --------------------------------------------------
        feat_names_fold = list(fold_cols) + ["macro_PC1"]
        fold_feature_names.append(feat_names_fold)

        if hasattr(model, "coef_"):
            coefs = np.abs(model.coef_[0])
            fold_importances.append(coefs)
        elif hasattr(model, "feature_importances_"):
            fold_importances.append(model.feature_importances_)
        else:
            fold_importances.append(np.zeros(len(feat_names_fold)))

    # --------------------------------------------------
    # Aggregate metrics across folds
    # --------------------------------------------------
    if not metrics_list:
        print(f"[CV][{name}] WARNING: no usable folds.")
        return None

    dfm = pd.DataFrame(metrics_list)
    mean_metrics = dfm.mean().to_dict()

    out = {
        "model": name,
        **{k: float(v) for k, v in mean_metrics.items()},
        "fold_fprs": fold_fprs,
        "fold_tprs": fold_tprs,
        "fold_aucs": fold_aucs,
        "fold_y_true": fold_y_true,
        "fold_probs": fold_probs,
        "fold_importances": fold_importances,
        "fold_feature_names": fold_feature_names,
    }

    # ------------------------------------------------------------------
    # Make evaluation.py happy: expose the keys it expects
    #   - roc_curves: list of dicts {fpr, tpr, auc} per fold
    #   - y_true_all, y_score_all: concatenated for calibration/PR etc.
    #   - feature_importances_mean, feature_names: for importance plots
    # ------------------------------------------------------------------

    # 1) ROC curves per fold
    roc_curves = []
    for fpr, tpr, auc in zip(fold_fprs, fold_tprs, fold_aucs):
        roc_curves.append({"fpr": fpr, "tpr": tpr, "auc": auc})

    if fold_y_true and fold_probs:
        y_true_all = np.concatenate(fold_y_true)
        y_score_all = np.concatenate(fold_probs)
    else:
        y_true_all = np.array([])
        y_score_all = np.array([])

    # 2) Aggregate feature importances
    if fold_importances and fold_feature_names:
        # Use the first fold as reference feature ordering
        feature_names = fold_feature_names[0]
        aligned_importances = []

        for imp, names in zip(fold_importances, fold_feature_names):
            # Only average folds that have the same feature order/length
            if list(names) == list(feature_names) and len(imp) == len(feature_names):
                aligned_importances.append(imp)

        if aligned_importances:
            feature_importances_mean = np.mean(
                np.vstack(aligned_importances), axis=0
            )
        else:
            feature_importances_mean = np.zeros(len(feature_names))
    else:
        feature_names = []
        feature_importances_mean = np.array([])

    out.update(
        {
            "roc_curves": roc_curves,
            "y_true_all": y_true_all,
            "y_score_all": y_score_all,
            "feature_importances_mean": feature_importances_mean,
            "feature_names": feature_names,
        }
    )

    return out








# =====================================================================
# 4. MAIN EXPERIMENT ENTRY POINT FOR main.py
# =====================================================================

def run_experiment(cfg: Config):
    X, y = prepare_dataset_for_prediction(cfg)

    splits = build_time_series_splits(
        n_samples=len(X),
        n_splits=cfg.n_splits_cv,
        min_train_fraction=cfg.min_train_fraction_cv,
    )
    print(f"[CV] Using {len(splits)} expanding-window folds.")

    # Hyperparameter grids
    logit_grid = [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}]
    rf_grid = [
        {"n_estimators": 200, "max_depth": 3, "min_samples_leaf": 5, "max_features": "sqrt"},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 3, "max_features": "sqrt"},
        {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
    ]
    gb_grid = [
        {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3},
        {"n_estimators": 300, "learning_rate": 0.10, "max_depth": 3},
    ]

    results = []

    # ---------------- Logistic Regression ----------------
    best_lr, best_auc = None, -np.inf
    for params in logit_grid:
        print(f"[Tuning] Logistic Regression params: {params}")
        base = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            **params,
        )
        m = evaluate_model_cv("Logistic Regression", base, X, y, splits, cfg)
        if m is None:
            continue
        if m["roc_auc"] > best_auc:
            best_lr, best_auc = m, m["roc_auc"]
    if best_lr is not None:
        results.append(best_lr)
        print(f"[Best] Logistic Regression: {best_lr}")
    else:
        print("[Best] Logistic Regression: no usable folds, skipping.")

    # ---------------- Random Forest ----------------
    best_rf, best_auc = None, -np.inf
    for params in rf_grid:
        print(f"[Tuning] Random Forest params: {params}")
        base = RandomForestClassifier(
            random_state=cfg.random_state,
            class_weight="balanced",
            n_jobs=-1,
            **params,
        )
        m = evaluate_model_cv("Random Forest", base, X, y, splits, cfg)
        if m is None:
            continue
        if m["roc_auc"] > best_auc:
            best_rf, best_auc = m, m["roc_auc"]
    if best_rf is not None:
        results.append(best_rf)
        print(f"[Best] Random Forest: {best_rf}")
    else:
        print("[Best] Random Forest: no usable folds, skipping.")

    # ---------------- Gradient Boosting ----------------
    best_gb, best_auc = None, -np.inf
    for params in gb_grid:
        print(f"[Tuning] Gradient Boosting params: {params}")
        base = GradientBoostingClassifier(
            random_state=cfg.random_state,
            **params,
        )
        m = evaluate_model_cv("Gradient Boosting", base, X, y, splits, cfg)
        if m is None:
            continue
        if m["roc_auc"] > best_auc:
            best_gb, best_auc = m, m["roc_auc"]
    if best_gb is not None:
        results.append(best_gb)
        print(f"[Best] Gradient Boosting: {best_gb}")
    else:
        print("[Best] Gradient Boosting: no usable folds, skipping.")

    print(f"[Done] Tuned models evaluated. Returning {len(results)} result rows.")
    return results

def plot_mean_roc_cv(results, outdir: str, dpi: int = 150, n_points: int = 100) -> None:
    """
    For each model in `results`, compute the mean ROC curve across folds
    and a +/- 1 std confidence band, then save a separate plot.

    Expects each `res` in results to contain:
        - 'model'
        - 'fold_fprs': list of np.ndarray
        - 'fold_tprs': list of np.ndarray
    """
    os.makedirs(outdir, exist_ok=True)

    for res in results:
        if res is None:
            continue
        fprs = res.get("fold_fprs", [])
        tprs = res.get("fold_tprs", [])
        if not fprs or not tprs:
            continue

        mean_fpr = np.linspace(0.0, 1.0, n_points)
        tprs_interp = []

        for fpr, tpr in zip(fprs, tprs):
            # Ensure increasing fpr for interpolation
            order = np.argsort(fpr)
            fpr_sorted = fpr[order]
            tpr_sorted = tpr[order]
            tpr_i = np.interp(mean_fpr, fpr_sorted, tpr_sorted)
            tprs_interp.append(tpr_i)

        tprs_interp = np.asarray(tprs_interp)
        mean_tpr = tprs_interp.mean(axis=0)
        std_tpr = tprs_interp.std(axis=0)

        mean_auc = np.mean(res.get("fold_aucs", []))
        std_auc = np.std(res.get("fold_aucs", []))

        plt.figure(figsize=(6, 6))
        plt.plot(mean_fpr, mean_tpr, lw=2,
                 label=f"Mean ROC (AUC={mean_auc:.2f}±{std_auc:.2f})")
        plt.fill_between(
            mean_fpr,
            np.maximum(mean_tpr - std_tpr, 0.0),
            np.minimum(mean_tpr + std_tpr, 1.0),
            alpha=0.2,
        )
        plt.plot([0, 1], [0, 1], "k--", lw=1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{res['model']} – Mean ROC over folds")
        plt.legend(loc="lower right")
        plt.tight_layout()

        fname = f"roc_mean_cv_{res['model'].lower().replace(' ', '_')}.png"
        plt.savefig(os.path.join(outdir, fname), dpi=dpi)
        plt.close()



def plot_calibration_curves(results, outdir: str, dpi: int = 150, n_bins: int = 10) -> None:
    """
    For each model, aggregate predicted probabilities and true labels
    across all folds and plot a reliability diagram (calibration curve).
    """
    os.makedirs(outdir, exist_ok=True)

    for res in results:
        if res is None:
            continue

        y_folds = res.get("fold_y_true", [])
        p_folds = res.get("fold_probs", [])
        if not y_folds or not p_folds:
            continue

        y_all = np.concatenate(y_folds)
        p_all = np.concatenate(p_folds)

        if y_all.ndim != 1 or p_all.ndim != 1 or len(np.unique(y_all)) < 2:
            continue

        prob_true, prob_pred = calibration_curve(
            y_all, p_all, n_bins=n_bins, strategy="quantile"
        )

        plt.figure(figsize=(6, 6))
        plt.plot(prob_pred, prob_true, marker="o", lw=2, label=res["model"])
        plt.plot([0, 1], [0, 1], "k--", lw=1)
        plt.xlabel("Predicted probability (crisis)")
        plt.ylabel("Observed frequency (crisis)")
        plt.title(f"Calibration curve – {res['model']}")
        plt.legend(loc="upper left")
        plt.tight_layout()

        fname = f"calibration_{res['model'].lower().replace(' ', '_')}.png"
        plt.savefig(os.path.join(outdir, fname), dpi=dpi)
        plt.close()


def plot_feature_importance_stability(
    results,
    outdir: str,
    dpi: int = 150,
    top_k: int = 15,
) -> None:
    """
    For each model that provides feature importances or coefficients, compute
    mean and std of importances across folds (for folds with compatible
    feature sets) and plot a horizontal bar chart of the top_k features.
    """
    os.makedirs(outdir, exist_ok=True)

    for res in results:
        if res is None:
            continue

        imps_list = res.get("fold_importances", [])
        names_list = res.get("fold_feature_names", [])

        # Filter out folds without importances or names
        valid = [
            (imp, names)
            for imp, names in zip(imps_list, names_list)
            if imp is not None and names is not None
        ]
        if len(valid) < 2:
            continue  # not enough folds with consistent info

        # Keep only folds with the most common feature-set length
        lengths = [len(names) for _, names in valid]
        max_len = max(set(lengths), key=lengths.count)
        valid = [(imp, names) for (imp, names) in valid if len(names) == max_len]
        if len(valid) < 2:
            continue

        imps_arr = np.vstack([imp for (imp, _) in valid])
        feat_names = valid[0][1]  # assume same order for remaining folds

        mean_imp = imps_arr.mean(axis=0)
        std_imp = imps_arr.std(axis=0)

        # Take absolute value in case of signed coefficients
        mean_imp = np.abs(mean_imp)

        # Select top_k features
        idx_sorted = np.argsort(mean_imp)[::-1][:top_k]
        top_names = [feat_names[i] for i in idx_sorted]
        top_mean = mean_imp[idx_sorted]
        top_std = std_imp[idx_sorted]

        # Plot
        y_pos = np.arange(len(top_names))
        plt.figure(figsize=(8, max(4, 0.3 * len(top_names))))
        plt.barh(y_pos, top_mean, xerr=top_std)
        plt.yticks(y_pos, top_names)
        plt.gca().invert_yaxis()
        plt.xlabel("Mean importance (± std across folds)")
        plt.title(f"Feature importance stability – {res['model']}")
        plt.tight_layout()

        fname = f"feature_importance_stability_{res['model'].lower().replace(' ', '_')}.png"
        plt.savefig(os.path.join(outdir, fname), dpi=dpi)
        plt.close()


