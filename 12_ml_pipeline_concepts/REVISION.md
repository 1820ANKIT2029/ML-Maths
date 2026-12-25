# Module 12 · Revision guide

[All 49 lessons and problem sets](README.md)

## Notation

Each lesson defines its own symbols. Unless a topic states otherwise, rows represent examples and column vectors represent quantities attached to those examples.

| Symbol | Meaning |
|---|---|
| $n,d,k$ | Number of examples, original features and transformed features |
| $X\in\mathbb R^{n\times d}$ | Input matrix with row $x_i^\top$ |
| $y,\hat y\in\mathbb R^n$ | Observations and predictions for a scalar response |
| $T,V,E$ | Training, validation and final evaluation index sets |
| $X_T$ | Rows selected by T |
| $\mathbf1_m,I_m$ | Vector of m ones and identity matrix of order m |
| $\operatorname{diag}(v)$ | Diagonal matrix with vector v along its diagonal |
| $\operatorname{diag}(A)$ | Vector of diagonal entries when A is square |
| $A\odot B$ | Elementwise product of two arrays of the same shape |
| $\ell(y_i,\hat y_i)$ | Loss for one decision |
| $\theta,\lambda$ | Fitted parameters and a setting chosen in development |

**Three ways to read a matrix.** Left multiplication can aggregate rows. Right multiplication can mix columns. A transpose switches the role of rows and columns. In the diagrams, follow the highlighted first row and first column to reconstruct the first output entry.

## From raw rows to a fitted rule

Suppose a delivery team scores each shipment at dispatch. The outcome becomes known 48 hours later. Each feature needs an availability time, and each training label must have matured before fitting. A customer average computed after dispatch can leak even when the underlying database stores each shipment's original date.

~~~text
historical rows                    later rows
|--------- development ---------|  |----- final test -----|
  train -> validation
  train ----------> validation
  train ----------------> validation
                  choose a recipe
  refit on eligible development -> score once on later rows
~~~

Choose a time gap according to label availability. For a forecast at time t, a training example dispatched at s is eligible only if its label is available by t. With a fixed 48-hour delay this requires $s+48\text{ hours}\le t$. If incoming shipments also belong to unseen customers, evaluate that extra requirement with group separation.

### Why preprocessing belongs inside each fit

For a training set T, let $\mu_T=X_T^\top\mathbf1_{|T|}/|T|$ be the training mean vector and $D_T$ the diagonal matrix of training standard deviations. Give a constant column a scale of one or remove it. For any set S, use

$$
Z_S=(X_S-\mathbf1_{|S|}\mu_T^\top)D_T^{-1}.
$$

If the training values are 2 and 4, the mean is 3 and the population standard deviation is 1. A validation value of 9 maps to 6. Including 9 in the fit moves the mean to 5 and makes the apparent shift smaller. Apply the same reasoning to imputation, vocabulary selection, projections and feature screening. For supervised encoders, construct training features with out-of-fold or past-only labels to avoid self-influence.

### What does model selection optimize?

Let $\Phi_T$ be a transformation learned on T, $f_\theta$ a predictor and $\Omega$ a penalty. For a candidate penalty weight $\lambda$, the inner fit solves

$$
\hat\theta_{T,\lambda}\in\arg\min_\theta
\left[\frac1{|T|}\sum_{i\in T}\ell(y_i,f_\theta(\Phi_T(x_i)))+\lambda\Omega(\theta)\right].
$$

In fold j, train on $T_j$ and evaluate on $V_j$. For additive losses the pooled validation criterion is

$$
\hat R(\lambda)=
\frac{\sum_{j=1}^K\sum_{i\in V_j}
\ell(y_i,f_{\hat\theta_{T_j,\lambda}}(\Phi_{T_j}(x_i)))}
{\sum_{j=1}^K |V_j|}.
$$

Each validation appearance gets the same weight. Repeated windows may count a case more than once. If each customer deserves equal importance, average within customer first. If every fold deserves equal importance, average fold means. Decide which population the result should describe.

## Worked case · A delay alert

A needless alert costs 2 and a missed delay costs 8. A correct decision costs zero. For a calibrated delay probability p, the expected costs of staying silent and raising an alert are $8p$ and $2(1-p)$. Alert when $p>0.2$, with either action acceptable at equality.

For three shipments, columns are distributions over on-time and late outcomes. Rows of the first matrix correspond to silence and alert.

$$
\begin{bmatrix}0&8\\2&0\end{bmatrix}
\begin{bmatrix}0.9&0.7&0.2\\0.1&0.3&0.8\end{bmatrix}
=\begin{bmatrix}0.8&2.4&6.4\\1.8&1.4&0.4\end{bmatrix}.
$$

Taking the smaller entry in each column gives silence, alert, alert. If the team can issue just one alert, compare the savings relative to silence. The second shipment saves 1 in expectation and the third saves 6. Spend the alert on the third.

**What if the probabilities were estimated on oversampled data?** Check calibration on validation observations with realistic prevalence before using the threshold. If alerts change the outcome, a prediction of delay alone cannot establish the benefit of intervening.

**How should two candidate rules be compared?** Record per-shipment cost on identical folds, then examine paired differences. Keep customer histories together when they are the independent unit. Use nested selection or a locked test period for a final estimate. Repeatedly inspecting the test period makes it part of development.

## Diagnose the result

| Observation | First question | Next experiment |
|---|---|---|
| Nearly perfect validation | Is a future field, duplicate or shared identity revealing the label? | [Rebuild the split and restrict features](notes/29_leakage.md) |
| High accuracy, many expensive misses | Is the metric aligned with the decision? | [Plot cost against threshold](notes/33_classification_metrics.md) |
| Both losses high | Is the recipe too restrictive or the optimizer stalled? | [Sweep capacity on the same folds](notes/47_fit_diagnostics.md) |
| Validation deteriorates while training improves | Is the model sensitive to sampling noise? | [Compare shrinkage strengths](notes/49_regularization.md) |
| Different winners across splits | How large are the paired effects? | [Examine uncertainty at the independent unit](notes/38_paired_tests.md) |
| Performance falls after deployment | Did population weights or the conditional label law change? | [Test the assumptions behind reweighting](notes/48_generalization.md) |

## Closed-book checks

1. Two disjoint folds have 10 and 90 rows, with mean losses 0.1 and 0.3. What does a random validation row cost on average?
2. You evaluate 100 settings on a single validation set. Can the winning validation score serve as an unbiased estimate for the selected pipeline?
3. A model predicts 1 and 5 over two equally likely training samples. The conditional target mean is 4 and noise variance is 2. What is its expected squared error?

<details>
<summary>Worked answers</summary>

1. The pooled loss is $(10\cdot0.1+90\cdot0.3)/100=0.28$. Equal weighting of folds gives 0.2.
2. Selection favors favorable estimation errors. Use a fresh final sample or repeat the entire search inside outer training folds.
3. The prediction mean is 3, squared bias is 1 and variance is 4. Independent fresh noise adds 2, giving 7.

</details>
