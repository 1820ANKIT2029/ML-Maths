# Module 12: ML Pipeline Concepts

- **PDF Reference:** pp. 13–24
- **Status:** Scaffolded
- **Structure:** `notes/` (Markdown theory & derivations), `notebooks/` (worked examples & leak-free pipelines)

## Syllabus Checklist

### 1–3. Framing, Ingestion & Validation

- [ ] 1. Problem definition
- [ ] 2. Data collection and ingestion
- [ ] 3. Data validation (Great Expectations, TFX)

### 4. Data Cleaning

- [ ] a. Missing Values (12 methods: Mean/Median/Mode, ffill/bfill, KNN, MICE, Regression, Random Sample, Hot-Deck, Multiple, Indicator, Listwise, Pairwise, GAIN/MissForest)
- [ ] b. Duplicates & Inconsistencies (10 methods: Exact, Fuzzy/Levenshtein/Jaccard, Blocking, Entity Resolution, Spell Check, Category Std, Case, Whitespace, Casting, Schema)
- [ ] c. Outliers (12 methods: Z-Score, Modified Z-Score/MAD, IQR, Tukey, Winsorization, Log, IsoForest, LOF, DBSCAN, Elliptic Envelope, OCSVM, Mahalanobis)
- [ ] d. Noise Reduction (8 methods: Smoothing, Binning, Regression, Wavelet, Savitzky-Golay, Gaussian, Median, Hampel)

### 5. Data Preprocessing

- [ ] a. Scaling & Normalization (MinMax, Standard, Robust, MaxAbs, L1, L2, Log, Box-Cox, Yeo-Johnson, Power, Quantile)
- [ ] b. Categorical Encoding (Label, Ordinal, OHE, Dummy, Binary, BaseN, Hashing, Target, LOO, WoE, James-Stein, Frequency, Embeddings)
- [ ] c. Imbalanced Data (15 methods: ROS, SMOTE, ADASYN, Borderline/SVM-SMOTE, RUS, Tomek, ENN, CNN, NearMiss, Cluster Centroids, SMOTETomek, SMOTEENN, Class Weights, BalancedBagging)
- [ ] d. Text Preprocessing (12 steps)
- [ ] e. Image Preprocessing (11 steps)

### 6. Exploratory Data Analysis (EDA)

- [ ] a. Univariate Analysis (12 items)
- [ ] b. Bivariate & Multivariate Analysis (12 items)
- [ ] c. Dim Reduction for Visualization (8 methods)
- [ ] d. Data Profiling & Reporting (9 items)

### 7. Feature Engineering

- [ ] a. Numerical Transformations (10)
- [ ] b. Datetime Features (10)
- [ ] c. Text Features (9)
- [ ] d. Aggregation & Group Features (6)
- [ ] e. Automated FE (Featuretools/DFS, AutoFeat, TPOT, H2O, OpenFE, Feature Engine)

### 8. Feature Selection

- [ ] a. Filter Methods (14)
- [ ] b. Wrapper Methods (10)
- [ ] c. Embedded Methods (10)
- [ ] d. Dim Reduction as Selection (6)

### 9–10. Splitting & Cross-Validation

- [ ] 9a. Basic Splits (5)
- [ ] 9b. Time-Aware Splits (5)
- [ ] 9c. Group-Aware Splits (5)
- [ ] 9d. Data Leakage Prevention (5)
- [ ] 10a. Standard CV (7)
- [ ] 10b. Specialized CV (9: TimeSeries, Blocked, Group, StratifiedGroup, LOGO, Nested, Adversarial, Purged, CPCV)
- [ ] 10c. CV Best Practices (6)

### 11. Model Evaluation & Metrics

- [ ] a. Classification (20 metrics incl. Calibration, Platt, Isotonic)
- [ ] b. Regression (13 metrics)
- [ ] c. Clustering (9 metrics)
- [ ] d. Ranking & Retrieval (5 metrics)
- [ ] e. NLP / Generation (11 metrics)
- [ ] f. Statistical Testing for Model Comparison (8 tests)

### 12–13. Model Selection & Hyperparameter Tuning

- [ ] 12a. Criteria & Scoring (9)
- [ ] 12b. Comparison Methods (9)
- [ ] 12c. AutoML (9)
- [ ] 13a. Search Strategies (14)
- [ ] 13b. NAS (7)
- [ ] 13c. Tuning Frameworks (10)
- [ ] 13d. Early Stopping & Pruning (5)

### 14–17. Bias-Variance, Fit, Generalization & Regularization

- [ ] 14a–c. Bias-Variance Tradeoff (Decomposition, Double Descent, Grokking, Diagnostics, Management)
- [ ] 15a–d. Overfitting & Underfitting (Detection & Remedies)
- [ ] 16a–c. Generalization (PAC, VC, Rademacher, SRM/ERM, NFL, MDL, Kolmogorov, Benign Overfitting, Shift Handling)
- [ ] 17a–e. Regularization (Penalty-based, Architecture-based, Data-based, Training-based, Bayesian & Implicit)
