# Stroke Risk Prediction & Custom Gradient Boosting Classifier

Machine learning pipeline for stroke risk prediction on an imbalanced dataset, featuring a custom Gradient Boosting Classifier built from scratch in NumPy using log-odds residuals, Newton-Raphson leaf updates, and stochastic subsampling. Benchmarked against weighted Logistic Regression and Random Forest to maximize minority-class recall.

# Project Overview

In clinical screening tasks like stroke prediction, positive cases represent a small fraction of the data (~5%), making standard accuracy misleading and false negatives costly. This project builds an end-to-end preprocessing, modeling, and evaluation pipeline focused on maximizing **Recall** for the high-risk `Stroke` class.

# Key Highlights
* **Custom Gradient Boosting from Scratch:** Implemented binary log-loss gradient boosting using `DecisionTreeRegressor` base learners, log-odds initialization, pseudo-residual fitting, Newton-Raphson leaf step optimization (\frac{\sum r_i}{\sum p_i(1 - p_i)}), learning rate shrinkage, and row subsampling.
* **Imbalanced Data Handling:** Applied class-weighted training (`sample_weight` / `class_weight`) and probability threshold tuning (`0.6` on baseline models) to prioritize sensitivity to minority stroke cases.
* **Leakage-Safe Preprocessing:** Engineered a `missing_bmi_flag` indicator prior to median imputation computed strictly on the training fold.

# Model Comparison

All models were evaluated on a stratified 80/20 train-test split using an identical preprocessing pipeline:

* **Logistic Regression** — **81% Stroke Recall** | 27% Precision | 81% Overall Accuracy
* **Random Forest**— **81% Stroke Recall** | 29% Precision | 84% Overall Accuracy
* **Custom Gradient Boost** — **84% Stroke Recall** | 27% Precision | 82% Overall Accuracy

# Pipeline Architecture

1. **Feature Engineering & Cleaning:**
   * Dropped non-predictive `id` column and filtered rare `Other` gender entries.
   * Created binary `missing_bmi_flag` to preserve missingness signal before imputing `bmi` with training-set medians.
   * One-hot encoded categorical features (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`).
2. **Model Training:**
   * **Logistic Regression:** `StandardScaler` + L2-regularized `LogisticRegression` trained with inverse-frequency sample weights.
   * **Random Forest:** 300-tree ensemble (`max_depth=6`, `min_samples_leaf=10`) with sample weighting.
   * **Custom `GradientBoostClassifier`:** 400 boosting rounds (`learning_rate=0.05`, `max_depth=2`, `subsample=0.8`) built as a Scikit-Learn-compatible estimator (`BaseEstimator`, `ClassifierMixin`).
3. **Evaluation & Interpretability:**
   * Compared classification reports, confusion matrices, and permutation feature importance across all three models.
