# Module 03 · Supervised Learning Algorithms

**43 study notes · 43 full lectures · 43 Colab problem sets**

[Independent problem · A sparse solver from residuals](../exercises/README.md#03-a-sparse-solver-from-residuals) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/03.md)

**[Open the revision guide](REVISION.md)** for [matrix notation](REVISION.md#matrix-notation), [all 43 topics](REVISION.md#topic-index) and [practice questions](REVISION.md#practice-questions). The [syllabus checklist](#syllabus-checklist) links to each seven-section study note, full lecture, derivation, worked example and notebook.

Start with [linear regression](notes/01_linear_regression.md), its [full lecture](lectures/01_linear_regression.md) and its [notebook](notebooks/01_linear_regression.ipynb). You will fit a delivery-time model by hand, check the arithmetic in NumPy and decide whether the model needs a fixed delay. The other lessons follow the same pattern.

## Core reading path

This route follows the supervised learning sequence in [Stanford's Autumn 2018 syllabus](https://cs229.stanford.edu/syllabus-autumn2018.html). The [CS229 archive](https://github.com/maxim5/cs229-2018-autumn) inspired the teaching format. These are original problems and worked solutions. The [complete checklist](#syllabus-checklist) includes additional methods and keeps this repository's numbering.

| Question | Lectures in order | Problem set |
|---|---|---|
| Which observations should have more influence? | [Least squares](lectures/01_linear_regression.md) and [weighted fitting](lectures/01_linear_regression.md#further-analysis) | [Combine two noisy readings](notebooks/01_linear_regression.ipynb) |
| How does a linear score become a probability? | [Logistic regression](lectures/05_logistic_regression.md) → [Newton steps and IRLS](lectures/10_irls.md) → [GLMs](lectures/09_generalized_linear_models.md) | [Find a Newton step that overshoots](notebooks/10_irls.ipynb) |
| What if we model the inputs within each class? | [LDA](lectures/16_lda.md) → [QDA](lectures/17_qda.md) → [Naive Bayes](lectures/13_naive_bayes.md) | [Test a duplicated word indicator](notebooks/13_naive_bayes.ipynb) |
| How can a margin use nonlinear features? | [SVM](lectures/19_svm.md) → [Kernel SVM](lectures/21_kernel_svm.md) | [Disprove a proposed kernel](notebooks/21_kernel_svm.ipynb) |
| Where does prediction error come from? | [Neighbor averaging](lectures/11_knn.md#further-analysis) → [Ridge](lectures/02_ridge_regression.md) → [Lasso](lectures/03_lasso_regression.md) | [Separate bias and variance exactly](notebooks/11_knn.ipynb) |
| Why combine trees? | [Decision trees](lectures/24_decision_trees.md) → [Random forests](lectures/28_random_forests.md) → [Boosting](lectures/33_gradient_boosting.md) | [Choose the length of a correction](notebooks/33_gradient_boosting.ipynb) |
| How does learning a hidden representation change training? | [Perceptron](lectures/40_perceptron.md) → [Multilayer networks](lectures/41_mlp.md) | [Rescale a hidden unit and compare gradients](notebooks/41_mlp.ipynb) |

## How to use each topic

1. Open the topic name in the [checklist](#syllabus-checklist). Read the intuition and trace the ASCII diagram before looking at the equations.
2. In section 4, follow the symbol table from one observation to the matrix equation. Try the worked example by hand. In **Further analysis**, attempt the written problem before revealing its solution. **Lecture** opens a longer treatment with numbered equations and additional exercises.
3. Section 6 explains preprocessing and how to judge the result. Open **Notebook** for the Python work. **Matrix check** verifies the highlighted entry, **Quick fit** runs a short independent pipeline, and the full experiment compares validation folds before a final test.
4. In section 7, check your recall with problem 1. Problems 2 and 3 correspond to the written and implementation tasks in the notebook. Use a related topic to compare assumptions.

## How to read a matrix derivation

The opening diagram in each lecture illustrates the model. The second figure shows an actual matrix product. Read the highlighted row from left to right, pair it with the highlighted column from top to bottom, multiply the pairs and add.

![The two design columns of the delivery-time example have zero inner product with the fitted residual.](diagrams/matrix/01_linear_regression.svg)

Why does the second result have to be zero? Increasing the slope by a small amount changes the predictions in proportion to the distances $1,2,3$. The weighted residual sum $1(0.5)+2(-1)+3(0.5)=0$ tells us that this change has no first-order benefit. The [projection proof](lectures/01_linear_regression.md#why-the-fitted-vector-is-a-projection) shows why every nonzero slope change actually increases the loss in this example.

### Connections across lectures

| Operation | First appearance | Where it returns |
|---|---|---|
| Sum contributions over examples | [Least-squares residuals](lectures/01_linear_regression.md#matrix-form) | [Logistic gradients](lectures/05_logistic_regression.md#matrix-form) and [backpropagation](lectures/41_mlp.md#matrix-form) |
| Project a vector onto a simpler set of predictions | [Fitting a line](lectures/01_linear_regression.md#worked-matrix-example) | [Computing tree leaf averages](lectures/25_regression_trees.md#matrix-form) and [fitting a boosting correction](lectures/33_gradient_boosting.md#matrix-form) |
| Replace a feature-space solve by a similarity matrix | [Kernel ridge regression](lectures/22_kernel_ridge.md#matrix-form) | [Radial networks](lectures/42_rbf_network.md#matrix-form) and [random hidden features](lectures/43_elm.md#matrix-form) |

For a parallel treatment of the classical methods, see the [CS229 notes in the revision guide](REVISION.md#further-reading). The worked examples and figures here use the notation and datasets in this module.

## One delivery, three different targets

Suppose you need a prediction when a courier **leaves the shop**. You know the distance, the dispatch time and the queue length. You do not yet know the actual arrival time. The question you ask determines what the model learns.

| Question | Training target | How to judge a prediction |
|---|---|---|
| [How many minutes will it take?](notes/01_linear_regression.md) | Observed duration in minutes | A prediction of 22 for a 25-minute trip incurs squared error $(25-22)^2=9$. |
| [Will it miss a 20-minute promise?](notes/05_logistic_regression.md) | 1 if duration exceeds 20, otherwise 0 | Assigning a 0.8 probability to an actual delay incurs log loss $-\log(0.8)\approx0.223$. |
| [How large a buffer do we need?](notes/39_ngboost.md) | Observed duration, used to fit a distribution | For a nominal 90% interval, count how often new durations fall inside it and record its width. |

The same trip can train all three models. A predicted mean of 22 minutes alone cannot tell you how often trips exceed 20. For instance, trips that always take 22 minutes and trips split equally between 14 and 30 minutes both average 22, yet their late rates are 100% and 50%.

## A first pass through the module

| Study question | Lessons in order | What to look for |
|---|---|---|
| How do I predict a number? | [01 Linear regression](notes/01_linear_regression.md) → [02 Ridge](notes/02_ridge_regression.md) → [07 Polynomial regression](notes/07_polynomial_regression.md) | A large residual can signal noise, unstable coefficients or a missing bend. |
| How do I predict a class? | [05 Logistic regression](notes/05_logistic_regression.md) → [11 KNN](notes/11_knn.md) → [21 Kernel SVM](notes/21_kernel_svm.md) | Compare a probability, a local vote and a signed margin. |
| Why combine trees? | [24 Decision trees](notes/24_decision_trees.md) → [28 Random forests](notes/28_random_forests.md) → [33 Gradient boosting](notes/33_gradient_boosting.md) | Explain which trees can train independently and which depend on earlier errors. |
| How certain is a prediction? | [08 Bayesian linear regression](notes/08_bayesian_linear_regression.md) → [15 Gaussian processes](notes/15_gaussian_processes.md) → [39 NGBoost](notes/39_ngboost.md) | Separate uncertainty about a function from variability in future observations. |
| How do networks learn features? | [40 Perceptron](notes/40_perceptron.md) → [41 MLP](notes/41_mlp.md) → [43 ELM](notes/43_elm.md) | Identify the weights that receive gradients and those that stay fixed. |

## Working in Google Colab

1. Pick a notebook below. Open it [locally in JupyterLab](../README.md#run-the-material) or use **File → Upload notebook** in Google Colab. A CPU runtime is sufficient. Each notebook generates its own data and has no dependency on other lessons.
2. For a short session, run **Quick fit** at the end. For topics 34, 35, 36 and 39, run the installation cell first. The independent example uses its own data and does not set up the longer experiment.
3. For the full lesson, start at the top. Derive the result in (a) and verify the small case and matrix product in (b). Try writing your own implementation in (c) before consulting the reference calculation. In (d), compare the validation scores with the baseline. Finish choosing settings before evaluating on the held-out test data in (e).
4. Write three sentences about your result. What did the model learn? Which comparison supports your conclusion? Where would you expect it to fail?

Lessons 34, 35, 36 and 39 include a Colab install cell for XGBoost, LightGBM, CatBoost and NGBoost respectively. The remaining labs use the [core scientific stack](../requirements.txt). The notebooks are supplied with empty outputs.

## Reading the experiments

For $n$ observations and $d$ features let $X$ be the design matrix, $x$ one feature vector, $w$ the coefficient vector and $r$ the residual vector. Use shapes to check an expression before calculating it.

| Expression | Result | Interpretation |
|---|---|---|
| $x^\top w$ | Scalar | Multiply corresponding entries and add them to get one score. |
| $Xw$ | $n\times 1$ | Apply the same weights to every row. |
| $X^\top r$ | $d\times 1$ | Compare each feature column with the residual vector. |
| $r^\top r$ | Scalar | Sum squared residuals. |
| $\partial J/\partial w_j$ | Scalar | For a smooth loss $J$, compare this derivative with $[J(w+h e_j)-J(w-h e_j)]/(2h)$. Here $h$ is a small positive step and $e_j$ is the $j$th unit vector. |

In the pipeline equation $\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)$, read right to left. The preprocessing step $\hat\phi_k$ transforms the row, then the model $\hat f_k$ predicts. For example, if a training fold has mean distance 4 and standard deviation 2, its scaler turns a validation distance of 7 into $(7-4)/2=1.5$. The validation row does not change the mean or the standard deviation.

- **Notation.** Each row of $X$ is one example with $d$ features, $n$ is the number of rows, $y$ is the target and $\hat y$ is a prediction. A superscript $\top$ means transpose. The intercept may be included as a column of ones. $\ell$ measures a single prediction error and $R$ averages it.
- **Scores.** Accuracy is the fraction of correct labels, so higher is better. RMSE is the square root of average squared error and has the target's units. Lower is better for RMSE, Poisson deviance and negative log density. A training objective may include a penalty omitted from the evaluation metric.
- **Comparisons.** Several labs reuse a seeded response curve or two noisy arcs. Compare methods on the same rows, folds and metric. Differences on separate datasets say little about which algorithm is stronger.
- **Data splits.** Each lab assumes independent examples. For repeated customers or future dates, review the [pipeline checklist](../12_ml_pipeline_concepts/README.md) and adapt both the holdout and the folds.

## Further study

- [MLU-Explain](https://mlu-explain.github.io/) — Try the linear and logistic regression demos. Which model would you use for minutes in transit, and which for the chance of a delay?
- [CS229 supervised learning cheat sheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning) — Review the regression and classification formulas, then compare how random forests and boosting combine trees.

## Syllabus checklist

### 1. Linear models

- [x] [Linear Regression](notes/01_linear_regression.md) · [Lecture](lectures/01_linear_regression.md) · [Derivation](lectures/01_linear_regression.md#why-the-fitted-vector-is-a-projection) · [Example](lectures/01_linear_regression.md#worked-matrix-example) · [Notebook](notebooks/01_linear_regression.ipynb)
- [x] [Ridge Regression (L2)](notes/02_ridge_regression.md) · [Lecture](lectures/02_ridge_regression.md) · [Derivation](lectures/02_ridge_regression.md#how-ridge-repairs-a-singular-system) · [Example](lectures/02_ridge_regression.md#worked-matrix-example) · [Notebook](notebooks/02_ridge_regression.ipynb)
- [x] [Lasso Regression (L1)](notes/03_lasso_regression.md) · [Lecture](lectures/03_lasso_regression.md) · [Derivation](lectures/03_lasso_regression.md#check-a-lasso-solution-without-running-the-optimizer) · [Example](lectures/03_lasso_regression.md#worked-matrix-example) · [Notebook](notebooks/03_lasso_regression.ipynb)
- [x] [Elastic Net Regression](notes/04_elastic_net.md) · [Lecture](lectures/04_elastic_net.md) · [Derivation](lectures/04_elastic_net.md#elastic-net-as-lasso-on-extra-rows) · [Example](lectures/04_elastic_net.md#worked-matrix-example) · [Notebook](notebooks/04_elastic_net.ipynb)
- [x] [Logistic Regression](notes/05_logistic_regression.md) · [Lecture](lectures/05_logistic_regression.md) · [Derivation](lectures/05_logistic_regression.md#why-the-transpose-and-the-curvature-both-appear) · [Example](lectures/05_logistic_regression.md#worked-matrix-example) · [Notebook](notebooks/05_logistic_regression.ipynb)
- [x] [Softmax Regression](notes/06_softmax_regression.md) · [Lecture](lectures/06_softmax_regression.md) · [Derivation](lectures/06_softmax_regression.md#derive-the-softmax-jacobian-and-batch-gradient) · [Example](lectures/06_softmax_regression.md#worked-matrix-example) · [Notebook](notebooks/06_softmax_regression.ipynb)
- [x] [Polynomial Regression](notes/07_polynomial_regression.md) · [Lecture](lectures/07_polynomial_regression.md) · [Derivation](lectures/07_polynomial_regression.md#a-rank-test-for-extrapolation) · [Example](lectures/07_polynomial_regression.md#worked-matrix-example) · [Notebook](notebooks/07_polynomial_regression.ipynb)
- [x] [Bayesian Linear Regression](notes/08_bayesian_linear_regression.md) · [Lecture](lectures/08_bayesian_linear_regression.md) · [Derivation](lectures/08_bayesian_linear_regression.md#two-future-predictions-need-not-be-independent) · [Example](lectures/08_bayesian_linear_regression.md#worked-matrix-example) · [Notebook](notebooks/08_bayesian_linear_regression.ipynb)
- [x] [Generalized Linear Models (GLM)](notes/09_generalized_linear_models.md) · [Lecture](lectures/09_generalized_linear_models.md) · [Derivation](lectures/09_generalized_linear_models.md#one-calculation-for-three-canonical-links) · [Example](lectures/09_generalized_linear_models.md#worked-matrix-example) · [Notebook](notebooks/09_generalized_linear_models.ipynb)
- [x] [IRLS (Iteratively Reweighted Least Squares)](notes/10_irls.md) · [Lecture](lectures/10_irls.md) · [Derivation](lectures/10_irls.md#derive-irls-for-a-general-mean-function) · [Example](lectures/10_irls.md#worked-matrix-example) · [Notebook](notebooks/10_irls.ipynb)

### 2. Instance-based

- [x] [K-Nearest Neighbors (KNN)](notes/11_knn.md) · [Lecture](lectures/11_knn.md) · [Derivation](lectures/11_knn.md#from-a-distance-matrix-to-a-local-least-squares-problem) · [Example](lectures/11_knn.md#worked-matrix-example) · [Notebook](notebooks/11_knn.ipynb)
- [x] [Radius Neighbors](notes/12_radius_neighbors.md) · [Lecture](lectures/12_radius_neighbors.md) · [Derivation](lectures/12_radius_neighbors.md#what-does-an-all-zero-row-mean-algebraically) · [Example](lectures/12_radius_neighbors.md#worked-matrix-example) · [Notebook](notebooks/12_radius_neighbors.ipynb)

### 3. Probabilistic / Bayesian

- [x] [Naive Bayes (Gaussian, Multinomial, Bernoulli)](notes/13_naive_bayes.md) · [Lecture](lectures/13_naive_bayes.md) · [Derivation](lectures/13_naive_bayes.md#estimate-the-likelihood-tables-from-labeled-data) · [Example](lectures/13_naive_bayes.md#worked-matrix-example) · [Notebook](notebooks/13_naive_bayes.ipynb)
- [x] [Bayesian Networks](notes/14_bayesian_networks.md) · [Lecture](lectures/14_bayesian_networks.md) · [Derivation](lectures/14_bayesian_networks.md#why-summing-out-a-hidden-variable-changes-the-answer) · [Example](lectures/14_bayesian_networks.md#worked-matrix-example) · [Notebook](notebooks/14_bayesian_networks.ipynb)
- [x] [Gaussian Processes](notes/15_gaussian_processes.md) · [Lecture](lectures/15_gaussian_processes.md) · [Derivation](lectures/15_gaussian_processes.md#condition-a-joint-gaussian-by-block-elimination) · [Example](lectures/15_gaussian_processes.md#worked-matrix-example) · [Notebook](notebooks/15_gaussian_processes.ipynb)
- [x] [Linear Discriminant Analysis (LDA)](notes/16_lda.md) · [Lecture](lectures/16_lda.md) · [Derivation](lectures/16_lda.md#why-a-gaussian-model-can-give-logistic-probabilities) · [Example](lectures/16_lda.md#worked-matrix-example) · [Notebook](notebooks/16_lda.ipynb)
- [x] [Quadratic Discriminant Analysis (QDA)](notes/17_qda.md) · [Lecture](lectures/17_qda.md) · [Derivation](lectures/17_qda.md#find-the-quadratic-decision-surface-explicitly) · [Example](lectures/17_qda.md#worked-matrix-example) · [Notebook](notebooks/17_qda.ipynb)
- [x] [Mixture Discriminant Analysis](notes/18_mixture_discriminant_analysis.md) · [Lecture](lectures/18_mixture_discriminant_analysis.md) · [Derivation](lectures/18_mixture_discriminant_analysis.md#from-fractional-assignments-to-a-matrix-m-step) · [Example](lectures/18_mixture_discriminant_analysis.md#worked-matrix-example) · [Notebook](notebooks/18_mixture_discriminant_analysis.ipynb)

### 4. Kernel methods

- [x] [Support Vector Machines (SVM)](notes/19_svm.md) · [Lecture](lectures/19_svm.md) · [Derivation](lectures/19_svm.md#identify-which-rows-determine-the-separating-plane) · [Example](lectures/19_svm.md#worked-matrix-example) · [Notebook](notebooks/19_svm.ipynb)
- [x] [Support Vector Regression (SVR)](notes/20_svr.md) · [Lecture](lectures/20_svr.md) · [Derivation](lectures/20_svr.md#derive-the-dual-for-a-tube-with-two-sides) · [Example](lectures/20_svr.md#worked-matrix-example) · [Notebook](notebooks/20_svr.ipynb)
- [x] [Kernel SVM (RBF, Polynomial, Sigmoid)](notes/21_kernel_svm.md) · [Lecture](lectures/21_kernel_svm.md) · [Derivation](lectures/21_kernel_svm.md#solve-the-two-point-dual-exactly) · [Example](lectures/21_kernel_svm.md#worked-matrix-example) · [Notebook](notebooks/21_kernel_svm.ipynb)
- [x] [Kernel Ridge Regression](notes/22_kernel_ridge.md) · [Lecture](lectures/22_kernel_ridge.md) · [Derivation](lectures/22_kernel_ridge.md#why-a-small-kernel-eigenvalue-produces-strong-shrinkage) · [Example](lectures/22_kernel_ridge.md#worked-matrix-example) · [Notebook](notebooks/22_kernel_ridge.ipynb)
- [x] [Relevance Vector Machines (RVM)](notes/23_rvm.md) · [Lecture](lectures/23_rvm.md) · [Derivation](lectures/23_rvm.md#integrate-out-the-weights-before-selecting-centers) · [Example](lectures/23_rvm.md#worked-matrix-example) · [Notebook](notebooks/23_rvm.ipynb)

### 5. Tree-based

- [x] [Decision Trees (ID3, C4.5, CART)](notes/24_decision_trees.md) · [Lecture](lectures/24_decision_trees.md) · [Derivation](lectures/24_decision_trees.md#gini-reduction-is-a-reduction-in-multi-output-squared-error) · [Example](lectures/24_decision_trees.md#worked-matrix-example) · [Notebook](notebooks/24_decision_trees.ipynb)
- [x] [Regression Trees](notes/25_regression_trees.md) · [Lecture](lectures/25_regression_trees.md) · [Derivation](lectures/25_regression_trees.md#a-fitted-partition-is-a-projection-onto-leaf-averages) · [Example](lectures/25_regression_trees.md#worked-matrix-example) · [Notebook](notebooks/25_regression_trees.ipynb)
- [x] [Pruning Techniques](notes/26_pruning.md) · [Lecture](lectures/26_pruning.md) · [Derivation](lectures/26_pruning.md#why-larger-penalties-cannot-favor-a-larger-optimal-tree) · [Example](lectures/26_pruning.md#worked-matrix-example) · [Notebook](notebooks/26_pruning.ipynb)
- [x] [Extra Trees (Extremely Randomized Trees)](notes/27_extra_trees.md) · [Lecture](lectures/27_extra_trees.md) · [Derivation](lectures/27_extra_trees.md#score-many-random-questions-with-the-same-label-matrix) · [Example](lectures/27_extra_trees.md#worked-matrix-example) · [Notebook](notebooks/27_extra_trees.ipynb)

### 6. Ensemble methods (Bagging, Boosting, Stacking)

- [x] [Random Forests](notes/28_random_forests.md) · [Lecture](lectures/28_random_forests.md) · [Derivation](lectures/28_random_forests.md#the-part-of-the-variance-that-tree-count-cannot-remove) · [Example](lectures/28_random_forests.md#worked-matrix-example) · [Notebook](notebooks/28_random_forests.ipynb)
- [x] [Bagging (Bootstrap Aggregating)](notes/29_bagging.md) · [Lecture](lectures/29_bagging.md) · [Derivation](lectures/29_bagging.md#a-bootstrap-sample-is-a-row-selection-matrix) · [Example](lectures/29_bagging.md#worked-matrix-example) · [Notebook](notebooks/29_bagging.ipynb)
- [x] [Pasting](notes/30_pasting.md) · [Lecture](lectures/30_pasting.md) · [Derivation](lectures/30_pasting.md#quantify-diversity-using-the-membership-matrix) · [Example](lectures/30_pasting.md#worked-matrix-example) · [Notebook](notebooks/30_pasting.ipynb)
- [x] [Stacking (Stacked Generalization)](notes/31_stacking.md) · [Lecture](lectures/31_stacking.md) · [Derivation](lectures/31_stacking.md#derive-the-out-of-fold-design-as-a-sum-of-blocks) · [Example](lectures/31_stacking.md#worked-matrix-example) · [Notebook](notebooks/31_stacking.ipynb)
- [x] [Voting Classifiers](notes/32_voting.md) · [Lecture](lectures/32_voting.md) · [Derivation](lectures/32_voting.md#what-does-a-soft-vote-minimize) · [Example](lectures/32_voting.md#worked-matrix-example) · [Notebook](notebooks/32_voting.ipynb)
- [x] [Gradient Boosting Machines (GBM)](notes/33_gradient_boosting.md) · [Lecture](lectures/33_gradient_boosting.md) · [Derivation](lectures/33_gradient_boosting.md#boosting-as-a-sequence-of-projections) · [Example](lectures/33_gradient_boosting.md#worked-matrix-example) · [Notebook](notebooks/33_gradient_boosting.ipynb)
- [x] [XGBoost](notes/34_xgboost.md) · [Lecture](lectures/34_xgboost.md) · [Derivation](lectures/34_xgboost.md#why-the-leaf-optimization-separates-into-scalar-solves) · [Example](lectures/34_xgboost.md#worked-matrix-example) · [Notebook](notebooks/34_xgboost.ipynb)
- [x] [LightGBM](notes/35_lightgbm.md) · [Lecture](lectures/35_lightgbm.md) · [Derivation](lectures/35_lightgbm.md#why-a-histogram-can-be-subtracted) · [Example](lectures/35_lightgbm.md#worked-matrix-example) · [Notebook](notebooks/35_lightgbm.ipynb)
- [x] [CatBoost](notes/36_catboost.md) · [Lecture](lectures/36_catboost.md) · [Derivation](lectures/36_catboost.md#a-triangular-matrix-shows-exactly-which-labels-are-visible) · [Example](lectures/36_catboost.md#worked-matrix-example) · [Notebook](notebooks/36_catboost.ipynb)
- [x] [AdaBoost](notes/37_adaboost.md) · [Lecture](lectures/37_adaboost.md) · [Derivation](lectures/37_adaboost.md#derive-a-bound-on-the-training-error-from-the-weight-updates) · [Example](lectures/37_adaboost.md#worked-matrix-example) · [Notebook](notebooks/37_adaboost.ipynb)
- [x] [Histogram-based Gradient Boosting](notes/38_histogram_boosting.md) · [Lecture](lectures/38_histogram_boosting.md) · [Derivation](lectures/38_histogram_boosting.md#what-information-disappears-when-rows-share-a-bin) · [Example](lectures/38_histogram_boosting.md#worked-matrix-example) · [Notebook](notebooks/38_histogram_boosting.ipynb)
- [x] [NGBoost (Natural Gradient Boosting)](notes/39_ngboost.md) · [Lecture](lectures/39_ngboost.md) · [Derivation](lectures/39_ngboost.md#why-rescale-the-gradient-by-fisher-information) · [Example](lectures/39_ngboost.md#worked-matrix-example) · [Notebook](notebooks/39_ngboost.ipynb)

### 7. Neural networks (classical)

- [x] [Perceptron](notes/40_perceptron.md) · [Lecture](lectures/40_perceptron.md) · [Derivation](lectures/40_perceptron.md#how-one-mistake-moves-every-other-margin) · [Example](lectures/40_perceptron.md#worked-matrix-example) · [Notebook](notebooks/40_perceptron.ipynb)
- [x] [Multi-layer Perceptron (MLP)](notes/41_mlp.md) · [Lecture](lectures/41_mlp.md) · [Derivation](lectures/41_mlp.md#work-through-the-entire-xor-backward-pass) · [Example](lectures/41_mlp.md#worked-matrix-example) · [Notebook](notebooks/41_mlp.ipynb)
- [x] [Radial Basis Function Networks (RBF)](notes/42_rbf_network.md) · [Lecture](lectures/42_rbf_network.md) · [Derivation](lectures/42_rbf_network.md#distinguish-a-radial-network-from-kernel-ridge-regression) · [Example](lectures/42_rbf_network.md#worked-matrix-example) · [Notebook](notebooks/42_rbf_network.ipynb)
- [x] [Extreme Learning Machines (ELM)](notes/43_elm.md) · [Lecture](lectures/43_elm.md) · [Derivation](lectures/43_elm.md#one-factorization-fits-every-output) · [Example](lectures/43_elm.md#worked-matrix-example) · [Notebook](notebooks/43_elm.ipynb)
