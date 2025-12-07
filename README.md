# Financial Crisis Prediction with Network and Machine-Learning Models

This repository implements a complete, reproducible Python pipeline for forecasting financial crisis periods using market-based time series, macro-financial indicators, and network-theoretic measures.
The system constructs dynamic financial networks, extracts structural risk features, trains machine-learning models, and produces extensive diagnostics and SHAP-based interpretability outputs.

## 1. Main Features

End-to-end pipeline: data loading → cleaning → imputation → feature engineering → crisis labeling → model training → evaluation → interpretability.

Robust preprocessing:

Missing-data handling with MICE (IterativeImputer)

Outlier detection with Isolation Forest

Dynamic financial network construction from rolling correlations.

Graph-theoretic risk indicators (density, eigenvalues, centralities, entropy).

Machine-learning models: Logistic Regression, Random Forest, Gradient Boosting.

Cross-validation with reproducible splits.

SHAP explainability (global, local, dependence).

Automatic generation of high-quality figures (ROC curves, calibration, SHAP plots).

Modular architecture and complete reproducibility via a central Config object.

## 2. Repository Structure
.
|-- src/

|   |-- cleaning.py              # Missing data, outlier detection, imputation

|   |-- config.py                # Global configuration class

|   |-- crisis_label.py          # Crisis label construction

|   |-- data_loader.py           # Input data ingestion

|   |-- evaluation.py            # Evaluation metrics and diagnostic plots

|   |-- features.py              # Time-series & network feature construction

|   |-- interpretability.py      # SHAP explanations

|   |-- models.py                # ML models and training logic

|   |-- networks.py              # Correlation networks and graph metrics

|   |-- pipeline.py              # Full end-to-end pipeline

|

|-- data/                        # User-provided raw datasets

|-- outputs_crisis_prediction/   # Auto-generated outputs and plots

|-- README.md

## 3. Installation
Python version

Python 3.10 or later is recommended.

Install dependencies
pip install -r requirements.txt


Required libraries include:

- numpy
- pandas
- scipy
- matplotlib
- seaborn
-scikit-learn
- shap
- networkx

## 4. Running the Pipeline
Full crisis-prediction workflow
python -m src.pipeline --data-dir data --outdir outputs_crisis_prediction


Arguments:

--data-dir: folder with your raw time-series CSV files

--outdir: directory where results will be written

All results will appear under:

outputs_crisis_prediction/


including figures, CSV summaries, and logs.

## 5. Running SHAP Interpretability Only

If you only want to compute interpretability plots:

python -m src.interpretability --data-dir data --outdir outputs_crisis_prediction


This generates:

- shap_gradient_boosting_bar.png
- shap_gradient_boosting_beeswarm.png
- shap_gradient_boosting_dependence_<feature>.png

Saved under:

outputs_crisis_prediction/shap/

## 6. Data Requirements

The pipeline expects:

- Market-based time series
- CDS spreads
- Prices / returns
- Volatility measures
- Macroeconomic indicators
- Inflation
- Unemployment
- Interest rates
- Market indices

All series must be monthly and indexed by date.
data_loader.py aligns all files to a common calendar.

## 7. Configuration

All behavior is controlled through src/config.py, including:

- Paths (data_dir, outdir)
- Imputation settings (MICE parameters)
- Outlier detection thresholds
- Crisis label rules (returns thresholds, volatility conditions, smoothing)
- Feature-generation options
- ML hyperparameters
- Cross-validation options
- Random seeds for reproducibility

You may override settings from the command line or modify the Config class directly.

## 8. Outputs

Running the pipeline produces:

- Model evaluation model_comparison_auc_tuned.png
- Mean ROC curves (per model)
- Calibration curves (per model)  model_performance_summary.csv
- Feature diagnostics
- Correlation heatmaps
- Feature-importance stability plots
- Interpretability
- SHAP global bar plot
- SHAP beeswarm
- SHAP dependence plot(s)
- Crisis labels
- Logged statistics on label frequencies and horizon shifts

All of these are stored under:

outputs_crisis_prediction/

##9. Extending the Project

You may extend the system by:

Adding new predictive models in models.py

Defining new network metrics in networks.py

Modifying the crisis labeling logic in crisis_label.py

Adding new interpretability methods in interpretability.py

The architecture is fully modular: each module is independent and can be replaced or expanded with minimal editing.

##10. Reproducibility

The project ensures reproducibility through:

Centralized configuration (Config)

Controlled random seeds

Deterministic cross-validation folds

Stable MICE imputation settings (no posterior sampling)

Automatic output versioning by writing all results to a single directory

## 11. Getting Help

For questions, suggestions, or contributions, feel free to open an issue or submit a pull request
