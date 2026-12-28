# Module 12: ML Pipeline Concepts

**PDF reference** pp. 13–24 · **49 topics** · [Revision guide and notation](REVISION.md)

[Independent problem · New customers versus new rows](../exercises/README.md#12-new-customers-versus-new-rows) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/12.md)

How do we know whether a good validation score will survive deployment? Start with the decision, trace which data each step can see, then examine how uncertainty affects the final choice.

## How to study

1. **Note** — Read the motivating question and trace the diagram. Use the symbol table to predict the dimensions of each matrix product.
2. **Lecture** — Work through the derivation. Cover the answer to the follow-up question and try to derive it from the assumptions.
3. **Notebook** — Open the individual file in a Python CPU runtime in Colab. Solve the small example by hand before checking it and trying the experiment. The data are included or generated locally. The notebooks are saved without outputs.

These are original lessons and problem sets inspired by the [CS229 lecture and problem set format](https://github.com/maxim5/cs229-2018-autumn). The headings and scope follow the repository checklist. Where it specifies only a count, the method tables use representative choices. Each lab develops a central idea in depth. The tool surveys use small local experiments so you can study the algorithms without setting up external services.

## Suggested routes

- **First pipeline** — [Define the cost](notes/01_problem_definition.md) → [Choose a split](notes/26_basic_splits.md) → [Fit transformations](notes/08_scaling.md) → [Validate](notes/30_standard_cv.md) → [Set the threshold](notes/33_classification_metrics.md).
- **Investigate a suspicious result** — [Duplicates](notes/05_duplicates.md) → [Group splits](notes/28_group_splits.md) → [Leakage](notes/29_leakage.md) → [Matched comparisons](notes/40_model_comparison.md).
- **Understand model complexity** — [Bias and variance](notes/46_bias_variance.md) → [Fit diagnostics](notes/47_fit_diagnostics.md) → [Generalization](notes/48_generalization.md) → [Ridge and implicit bias](notes/49_regularization.md).

## Further study

- [Feature Engineering and Selection](https://bookdown.org/max/FES/) — Use Chapters 5, 6 and 8 to plan categorical encoding, numeric transformations and missing-value handling.
- [MLU-Explain](https://mlu-explain.github.io/) — Look at the cross-validation diagrams. Which rows can you use to fit a scaler in each fold?

## Syllabus Checklist

### 1–3. Framing, Ingestion & Validation

- [x] 1. Problem definition · [Note](notes/01_problem_definition.md) · [Lecture](lectures/01_problem_definition.md) · [Notebook](notebooks/01_problem_definition.ipynb)
- [x] 2. Data collection and ingestion · [Note](notes/02_ingestion.md) · [Lecture](lectures/02_ingestion.md) · [Notebook](notebooks/02_ingestion.ipynb)
- [x] 3. Data validation (Great Expectations, TFX) · [Note](notes/03_data_validation.md) · [Lecture](lectures/03_data_validation.md) · [Notebook](notebooks/03_data_validation.ipynb)

### 4. Data Cleaning

- [x] a. Missing Values (12 methods: Mean/Median/Mode, ffill/bfill, KNN, MICE, Regression, Random Sample, Hot-Deck, Multiple, Indicator, Listwise, Pairwise, GAIN/MissForest) · [Note](notes/04_missing_values.md) · [Lecture](lectures/04_missing_values.md) · [Notebook](notebooks/04_missing_values.ipynb)
- [x] b. Duplicates & Inconsistencies (10 methods: Exact, Fuzzy/Levenshtein/Jaccard, Blocking, Entity Resolution, Spell Check, Category Std, Case, Whitespace, Casting, Schema) · [Note](notes/05_duplicates.md) · [Lecture](lectures/05_duplicates.md) · [Notebook](notebooks/05_duplicates.ipynb)
- [x] c. Outliers (12 methods: Z-Score, Modified Z-Score/MAD, IQR, Tukey, Winsorization, Log, IsoForest, LOF, DBSCAN, Elliptic Envelope, OCSVM, Mahalanobis) · [Note](notes/06_outliers.md) · [Lecture](lectures/06_outliers.md) · [Notebook](notebooks/06_outliers.ipynb)
- [x] d. Noise Reduction (8 methods: Smoothing, Binning, Regression, Wavelet, Savitzky-Golay, Gaussian, Median, Hampel) · [Note](notes/07_noise_reduction.md) · [Lecture](lectures/07_noise_reduction.md) · [Notebook](notebooks/07_noise_reduction.ipynb)

### 5. Data Preprocessing

- [x] a. Scaling & Normalization (MinMax, Standard, Robust, MaxAbs, L1, L2, Log, Box-Cox, Yeo-Johnson, Power, Quantile) · [Note](notes/08_scaling.md) · [Lecture](lectures/08_scaling.md) · [Notebook](notebooks/08_scaling.ipynb)
- [x] b. Categorical Encoding (Label, Ordinal, OHE, Dummy, Binary, BaseN, Hashing, Target, LOO, WoE, James-Stein, Frequency, Embeddings) · [Note](notes/09_encoding.md) · [Lecture](lectures/09_encoding.md) · [Notebook](notebooks/09_encoding.ipynb)
- [x] c. Imbalanced Data (15 methods: ROS, SMOTE, ADASYN, Borderline/SVM-SMOTE, RUS, Tomek, ENN, CNN, NearMiss, Cluster Centroids, SMOTETomek, SMOTEENN, Class Weights, BalancedBagging) · [Note](notes/10_imbalance.md) · [Lecture](lectures/10_imbalance.md) · [Notebook](notebooks/10_imbalance.ipynb)
- [x] d. Text Preprocessing (12 steps) · [Note](notes/11_text_preprocessing.md) · [Lecture](lectures/11_text_preprocessing.md) · [Notebook](notebooks/11_text_preprocessing.ipynb)
- [x] e. Image Preprocessing (11 steps) · [Note](notes/12_image_preprocessing.md) · [Lecture](lectures/12_image_preprocessing.md) · [Notebook](notebooks/12_image_preprocessing.ipynb)

### 6. Exploratory Data Analysis (EDA)

- [x] a. Univariate Analysis (12 items) · [Note](notes/13_univariate.md) · [Lecture](lectures/13_univariate.md) · [Notebook](notebooks/13_univariate.ipynb)
- [x] b. Bivariate & Multivariate Analysis (12 items) · [Note](notes/14_multivariate.md) · [Lecture](lectures/14_multivariate.md) · [Notebook](notebooks/14_multivariate.ipynb)
- [x] c. Dim Reduction for Visualization (8 methods) · [Note](notes/15_visual_projection.md) · [Lecture](lectures/15_visual_projection.md) · [Notebook](notebooks/15_visual_projection.ipynb)
- [x] d. Data Profiling & Reporting (9 items) · [Note](notes/16_profiling.md) · [Lecture](lectures/16_profiling.md) · [Notebook](notebooks/16_profiling.ipynb)

### 7. Feature Engineering

- [x] a. Numerical Transformations (10) · [Note](notes/17_numerical_features.md) · [Lecture](lectures/17_numerical_features.md) · [Notebook](notebooks/17_numerical_features.ipynb)
- [x] b. Datetime Features (10) · [Note](notes/18_datetime_features.md) · [Lecture](lectures/18_datetime_features.md) · [Notebook](notebooks/18_datetime_features.ipynb)
- [x] c. Text Features (9) · [Note](notes/19_text_features.md) · [Lecture](lectures/19_text_features.md) · [Notebook](notebooks/19_text_features.ipynb)
- [x] d. Aggregation & Group Features (6) · [Note](notes/20_group_features.md) · [Lecture](lectures/20_group_features.md) · [Notebook](notebooks/20_group_features.ipynb)
- [x] e. Automated FE (Featuretools/DFS, AutoFeat, TPOT, H2O, OpenFE, Feature Engine) · [Note](notes/21_automated_features.md) · [Lecture](lectures/21_automated_features.md) · [Notebook](notebooks/21_automated_features.ipynb)

### 8. Feature Selection

- [x] a. Filter Methods (14) · [Note](notes/22_filter_selection.md) · [Lecture](lectures/22_filter_selection.md) · [Notebook](notebooks/22_filter_selection.ipynb)
- [x] b. Wrapper Methods (10) · [Note](notes/23_wrapper_selection.md) · [Lecture](lectures/23_wrapper_selection.md) · [Notebook](notebooks/23_wrapper_selection.ipynb)
- [x] c. Embedded Methods (10) · [Note](notes/24_embedded_selection.md) · [Lecture](lectures/24_embedded_selection.md) · [Notebook](notebooks/24_embedded_selection.ipynb)
- [x] d. Dim Reduction as Selection (6) · [Note](notes/25_reduction_selection.md) · [Lecture](lectures/25_reduction_selection.md) · [Notebook](notebooks/25_reduction_selection.ipynb)

### 9–10. Splitting & Cross-Validation

- [x] 9a. Basic Splits (5) · [Note](notes/26_basic_splits.md) · [Lecture](lectures/26_basic_splits.md) · [Notebook](notebooks/26_basic_splits.ipynb)
- [x] 9b. Time-Aware Splits (5) · [Note](notes/27_time_splits.md) · [Lecture](lectures/27_time_splits.md) · [Notebook](notebooks/27_time_splits.ipynb)
- [x] 9c. Group-Aware Splits (5) · [Note](notes/28_group_splits.md) · [Lecture](lectures/28_group_splits.md) · [Notebook](notebooks/28_group_splits.ipynb)
- [x] 9d. Data Leakage Prevention (5) · [Note](notes/29_leakage.md) · [Lecture](lectures/29_leakage.md) · [Notebook](notebooks/29_leakage.ipynb)
- [x] 10a. Standard CV (7) · [Note](notes/30_standard_cv.md) · [Lecture](lectures/30_standard_cv.md) · [Notebook](notebooks/30_standard_cv.ipynb)
- [x] 10b. Specialized CV (9: TimeSeries, Blocked, Group, StratifiedGroup, LOGO, Nested, Adversarial, Purged, CPCV) · [Note](notes/31_specialized_cv.md) · [Lecture](lectures/31_specialized_cv.md) · [Notebook](notebooks/31_specialized_cv.ipynb)
- [x] 10c. CV Best Practices (6) · [Note](notes/32_cv_practice.md) · [Lecture](lectures/32_cv_practice.md) · [Notebook](notebooks/32_cv_practice.ipynb)

### 11. Model Evaluation & Metrics

- [x] a. Classification (20 metrics incl. Calibration, Platt, Isotonic) · [Note](notes/33_classification_metrics.md) · [Lecture](lectures/33_classification_metrics.md) · [Notebook](notebooks/33_classification_metrics.ipynb)
- [x] b. Regression (13 metrics) · [Note](notes/34_regression_metrics.md) · [Lecture](lectures/34_regression_metrics.md) · [Notebook](notebooks/34_regression_metrics.ipynb)
- [x] c. Clustering (9 metrics) · [Note](notes/35_clustering_metrics.md) · [Lecture](lectures/35_clustering_metrics.md) · [Notebook](notebooks/35_clustering_metrics.ipynb)
- [x] d. Ranking & Retrieval (5 metrics) · [Note](notes/36_ranking_metrics.md) · [Lecture](lectures/36_ranking_metrics.md) · [Notebook](notebooks/36_ranking_metrics.ipynb)
- [x] e. NLP / Generation (11 metrics) · [Note](notes/37_generation_metrics.md) · [Lecture](lectures/37_generation_metrics.md) · [Notebook](notebooks/37_generation_metrics.ipynb)
- [x] f. Statistical Testing for Model Comparison (8 tests) · [Note](notes/38_paired_tests.md) · [Lecture](lectures/38_paired_tests.md) · [Notebook](notebooks/38_paired_tests.ipynb)

### 12–13. Model Selection & Hyperparameter Tuning

- [x] 12a. Criteria & Scoring (9) · [Note](notes/39_selection_criteria.md) · [Lecture](lectures/39_selection_criteria.md) · [Notebook](notebooks/39_selection_criteria.ipynb)
- [x] 12b. Comparison Methods (9) · [Note](notes/40_model_comparison.md) · [Lecture](lectures/40_model_comparison.md) · [Notebook](notebooks/40_model_comparison.ipynb)
- [x] 12c. AutoML (9) · [Note](notes/41_automl.md) · [Lecture](lectures/41_automl.md) · [Notebook](notebooks/41_automl.ipynb)
- [x] 13a. Search Strategies (14) · [Note](notes/42_search_strategies.md) · [Lecture](lectures/42_search_strategies.md) · [Notebook](notebooks/42_search_strategies.ipynb)
- [x] 13b. NAS (7) · [Note](notes/43_architecture_search.md) · [Lecture](lectures/43_architecture_search.md) · [Notebook](notebooks/43_architecture_search.ipynb)
- [x] 13c. Tuning Frameworks (10) · [Note](notes/44_tuning_frameworks.md) · [Lecture](lectures/44_tuning_frameworks.md) · [Notebook](notebooks/44_tuning_frameworks.ipynb)
- [x] 13d. Early Stopping & Pruning (5) · [Note](notes/45_early_stopping.md) · [Lecture](lectures/45_early_stopping.md) · [Notebook](notebooks/45_early_stopping.ipynb)

### 14–17. Bias-Variance, Fit, Generalization & Regularization

- [x] 14a–c. Bias-Variance Tradeoff (Decomposition, Double Descent, Grokking, Diagnostics, Management) · [Note](notes/46_bias_variance.md) · [Lecture](lectures/46_bias_variance.md) · [Notebook](notebooks/46_bias_variance.ipynb)
- [x] 15a–d. Overfitting & Underfitting (Detection & Remedies) · [Note](notes/47_fit_diagnostics.md) · [Lecture](lectures/47_fit_diagnostics.md) · [Notebook](notebooks/47_fit_diagnostics.ipynb)
- [x] 16a–c. Generalization (PAC, VC, Rademacher, SRM/ERM, NFL, MDL, Kolmogorov, Benign Overfitting, Shift Handling) · [Note](notes/48_generalization.md) · [Lecture](lectures/48_generalization.md) · [Notebook](notebooks/48_generalization.ipynb)
- [x] 17a–e. Regularization (Penalty-based, Architecture-based, Data-based, Training-based, Bayesian & Implicit) · [Note](notes/49_regularization.md) · [Lecture](lectures/49_regularization.md) · [Notebook](notebooks/49_regularization.ipynb)
