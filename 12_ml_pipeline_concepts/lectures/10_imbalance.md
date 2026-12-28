# 12.5c · Imbalanced Data

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/10_imbalance.md) · [Lecture](../lectures/10_imbalance.md) · [Notebook](../notebooks/10_imbalance.ipynb)

**Syllabus coverage.** Imbalanced Data (15 methods: ROS, SMOTE, ADASYN, Borderline/SVM-SMOTE, RUS, Tomek, ENN, CNN, NearMiss, Cluster Centroids, SMOTETomek, SMOTEENN, Class Weights, BalancedBagging)

## 1. Why can 99 percent accuracy be useless?

When only one case in a hundred is positive, always predicting negative achieves 99 percent accuracy. Resampling changes training exposure. Class weighting changes the optimization objective. Choose a decision threshold using representative validation cases.

![Imbalanced Data · An always-negative model can achieve high accuracy while detecting zero positives. The operating point matters.](../diagrams/10_imbalance.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $y_i,p_i$ | binary label and predicted probability |
| $w_0,w_1$ | positive loss weights |
| $X$ | design matrix |
| $W$ | diagonal case weights |
| $\beta$ | logistic coefficients |

$$
L=-\sum_i w_{y_i}[y_i\log p_i+(1-y_i)\log(1-p_i)],\qquad \nabla_\beta L=X^\top W(p-y)\tag{1}
$$

Differentiating the sigmoid cross-entropy gives the probability residual. Weight each residual before computing the feature gradient. The population optimum at true probability r follows by differentiating the conditional weighted loss.

$$
p_w=\frac{w_1r}{w_1r+w_0(1-r)},\quad \frac{p_w}{1-p_w}=\frac{w_1}{w_0}\frac r{1-r}\tag{2}
$$

Reweighting shifts odds. A raw weighted score can misrepresent event frequency. Calibrate or choose costs on untouched validation data before testing.

## 3. A worked example

Multiply **Case weights** by **Residuals**. Predict the shape of **Weighted residuals** and compute its top-left entry.

![Case weights times Residuals gives Weighted residuals](../diagrams/matrix/10_imbalance.svg)

$$
\begin{bmatrix}1&0&0\\0&1&0\\0&0&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1/5\\1/5\\-1/2\end{bmatrix}=\begin{bmatrix}1/5\\1/5\\-2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/5) + (0)(1/5) + (0)(-1/2)=1/5$. The rare case contributes minus two to the intercept gradient. It outweighs the combined positive residuals of 0.4.

### What threshold corresponds to a weighted score of one half?

Equate positive and negative contributions to the denominator.

$$
w_1r=w_0(1-r)\quad\Rightarrow\quad r=w_0/(w_0+w_1)\tag{4}
$$

For a ninefold positive weight, the effective probability threshold is 0.1 under the population model.

## 4. Why split before oversampling?

Duplicates and interpolations crossing the split can expose validation information during fitting.

### Why keep test prevalence unchanged?

Precision and expected workload depend on the rate of positives in deployment.

### A probability and its weighted score

For positive class weights and $0<r<1$, differentiate $-w_1r\log p-w_0(1-r)\log(1-p)$. The derivative is $-w_1r/p+w_0(1-r)/(1-p)$ and the second derivative is positive. Setting the first to zero yields the stated $p_w$. At true rates zero or one the optimum is the corresponding boundary in the closed probability interval. A restricted logistic model may only approximate the pointwise optimum. For a row with label $y_i$, multiplying the loss derivative by $p_i(1-p_i)$ gives $w_{y_i}(p_i-y_i)$, then multiplying by the feature column and summing gives the gradient.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Positive weight | penalty for rare misses | low recall | excess false alerts |

**Strength.** Can improve attention to rare cases.

**Assumptions and limitations.** Synthetic interpolation may create impossible records or connect separate clusters.

**Time and space.** A weighted gradient costs $O(nd)$ and $O(n)$ extra weights. Brute-force neighbor search on m minority rows costs $O(m^2d)$.

| Method or check | How to use it |
|---|---|
| **ROS** | Duplicate minority examples. |
| **SMOTE** | Interpolate between minority neighbors. |
| **ADASYN** | Generate more samples near difficult regions. |
| **Borderline-SMOTE** | Focus on minority boundary points. |
| **SVM-SMOTE** | Use support vectors to identify boundary regions. |
| **RUS** | Randomly remove majority rows. |
| **Tomek links** | Inspect mutual nearest opposite-class neighbors. |
| **ENN** | Remove examples disagreeing with their neighborhood. |
| **CNN** | Condensed nearest neighbor keeps a prototype subset. |
| **NearMiss** | Choose majority cases by minority distances. |
| **Cluster centroids** | Replace majority clusters by representatives. |
| **SMOTETomek** | Interpolate then clean conflicting pairs. |
| **SMOTEENN** | Interpolate then apply neighborhood editing. |
| **Class weights** | Scale each label loss. |
| **Balanced bagging** | Resample separately for each ensemble member. |

## 6. Experiment

Compare unweighted and balanced logistic regression on fixed validation data at threshold one half.

<details>
<summary>Worked solution</summary>

Inspect recall, precision and log loss together. A gain in recall can accompany worse calibration.

</details>

## 7. Problem set

1. Why split before oversampling?
2. Why keep test prevalence unchanged?
3. Compare unweighted and balanced logistic regression on fixed validation data at threshold one half.

[Open the problem set](../notebooks/10_imbalance.ipynb) · [Train, Validation and Test Splits](../notes/26_basic_splits.md) · [Classification Metrics and Calibration](../notes/33_classification_metrics.md)

Further reading · [Imbalance](https://imbalanced-learn.org/stable/user_guide.html) · [Calibration](https://scikit-learn.org/stable/modules/calibration.html)
