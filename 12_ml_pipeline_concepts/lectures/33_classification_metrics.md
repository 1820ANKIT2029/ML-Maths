# 12.11a · Classification Metrics and Calibration

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/33_classification_metrics.md) · [Lecture](../lectures/33_classification_metrics.md) · [Notebook](../notebooks/33_classification_metrics.ipynb)

**Syllabus coverage.** Classification (20 metrics incl. Calibration, Platt, Isotonic)

## 1. How can a classifier with excellent accuracy miss every important case?

A detector that always predicts normal gets 99% accuracy when only one case in a hundred is positive. Evaluate three decisions separately. Can scores rank cases, do probabilities match observed rates, and does the chosen threshold lead to acceptable mistakes?

![Classification Metrics and Calibration · Raising the threshold cannot increase recall on fixed scores. Precision often rises, but it can fall if a true positive drops out.](../diagrams/33_classification_metrics.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $Y,H$ | n by 2 one-hot true and predicted labels, negative column first |
| $C$ | 2 by 2 counts, rows true and columns predicted |
| $p_i,t$ | predicted probability and decision threshold |
| $y_i$ | binary outcome for example i |
| $P,R$ | precision and recall |

$$
H_{i,2}=\mathbf1[p_i\ge t],\quad C=Y^\top H=\begin{bmatrix}TN&FP\\FN&TP\end{bmatrix}\tag{1}
$$

Each outer product contributes to exactly one cell. TP and TN are correct positives and negatives. FP counts false alarms and FN counts misses. Divide TP by all predicted positives for precision or by all actual positives for recall.

$$
P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN},\quad F_1=\frac{2PR}{P+R},\quad \mathrm{Brier}=\frac{\|p-y\|_2^2}{n}\tag{2}
$$

Specify a convention for zero denominators. Brier loss uses the original probabilities. Calibration asks whether among predictions near 0.7 the observed rate is near 70%. Fit a calibrator on predictions held out from base-model fitting.

## 3. A worked example

Multiply **True labels transposed** by **Decisions**. Predict the shape of **Counts** and compute its top-left entry.

![True labels transposed times Decisions gives Counts](../diagrams/matrix/33_classification_metrics.svg)

$$
\begin{bmatrix}1&1&0&0\\0&0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\0&1\\0&1\end{bmatrix}=\begin{bmatrix}1&1\\0&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(0) + (0)(0) + (0)(0)=1$. Three positive calls yield two hits. Precision is $2/3$, recall is one and F1 is $4/5$.

### What threshold minimizes conditional cost?

With calibrated probability p, compare expected false-alarm cost a times the chance of a negative against miss cost b times the chance of a positive. Assume correct actions cost zero and both costs are positive.

$$
a(1-p)\le bp\quad\Longleftrightarrow\quad p\ge a/(a+b)\tag{4}
$$

A miss costing four times a false alarm implies a threshold of 0.2.

## 4. Can ROC AUC stay fixed while calibration deteriorates?

Yes. Squaring probabilities preserves their order but generally changes event-rate agreement.

### Is a calibrator another metric?

Platt scaling and isotonic regression are fitted maps. Evaluate them on fresh observations using a reliability plot and a proper score.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Threshold | positive calls | many false alarms | many misses |

**Strength.** Counts translate directly to operational costs.

**Assumptions and limitations.** The best threshold can change with prevalence and costs.

**Time and space.** Counting takes $O(n)$ time and constant binary storage. Sorting a curve takes $O(n\log n)$ time and $O(n)$ space.

| Method or check | How to use it |
|---|---|
| **Accuracy** | Correct fraction. |
| **Balanced accuracy** | Mean recall across classes. |
| **Precision** | Fraction of positive calls correct. |
| **Recall** | Fraction of positives found. |
| **Specificity** | TN divided by all negatives. |
| **False positive rate** | One minus specificity. |
| **Negative predictive value** | TN divided by all negative calls. |
| **F1** | Harmonic mean of precision and recall. |
| **F-beta** | Weight recall more for beta above one. |
| **Macro F1** | Give classes equal weight. |
| **Micro F1** | Pool counts before computing F1. |
| **Matthews correlation** | Correlation of binary truth and decisions when defined. |
| **Cohen kappa** | Adjust agreement for marginal chance agreement. |
| **ROC AUC** | Probability a random positive outranks a random negative with half credit for ties. |
| **Average precision** | Sum precision weighted by recall increments. |
| **Log loss** | Mean negative log probability assigned to truth. |
| **Brier score** | Mean squared probability error. |
| **Expected calibration error** | Weight absolute bin gaps by bin frequency. |
| **Platt scaling** | Fit a sigmoid to held-out scores. |
| **Isotonic regression** | Fit a nondecreasing calibration map. |

## 6. Experiment

Choose a threshold by out-of-fold cost. Evaluate the locked rule on the test split.

<details>
<summary>Worked solution</summary>

Recall must be nonincreasing as the threshold rises. Confirm that the count matrix sums to the test size.

</details>

## 7. Problem set

1. Can ROC AUC stay fixed while calibration deteriorates?
2. Is a calibrator another metric?
3. Choose a threshold by out-of-fold cost. Evaluate the locked rule on the test split.

[Open the problem set](../notebooks/33_classification_metrics.ipynb) · [Imbalanced Data](../notes/10_imbalance.md) · [Statistical Tests for Model Comparison](../notes/38_paired_tests.md) · [Choosing a Scoring Rule](../notes/39_selection_criteria.md)

Further reading · [Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html) · [Calibration](https://scikit-learn.org/stable/modules/calibration.html) · [Confusion](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)
