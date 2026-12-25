# 12.9d · Data Leakage Prevention

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/29_leakage.md) · [Lecture](../lectures/29_leakage.md) · [Notebook](../notebooks/29_leakage.ipynb)

**Syllabus coverage.** Data Leakage Prevention (5)

## 1. Why might a near-perfect validation score collapse immediately after launch?

Leakage lets training or feature construction use information unavailable at prediction time. It can happen before model fitting, including during an innocent-looking feature screen or a join to later outcomes.

![Data Leakage Prevention · Validation rows can receive the transform but cannot influence its fitted parameters. The test stays sealed until choices are fixed.](../diagrams/29_leakage.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $T,V$ | disjoint training and validation sets |
| $X$ | feature matrix |
| $a$ | vector with training entries one over training size and zeros elsewhere |
| $\phi_T$ | learned transformation |
| $f_T$ | learner fitted after transformation |

$$
\mu_T=X^\top a,\quad Z_V=X_V-\mathbf1\mu_T^\top,\qquad \hat y_V=f_T(\phi_T(X_V))\tag{1}
$$

Both the scaler and learner depend on T. Validation outcomes only enter scoring. A global mean instead mixes training and validation means. Their sample sizes are $n_T,n_V$.

$$
\mu_{\rm all}-\mu_T=\frac{n_V}{n_T+n_V}(\mu_V-\mu_T)\tag{2}
$$

The difference exposes dependence on validation inputs. Supervised leakage can be much larger. Cross-fit target encoders and rerun selection in each split. Pipelines cannot repair a raw field generated after the decision.

## 3. A worked example

Multiply **Training weights** by **Feature**. Predict the shape of **Training mean** and compute its top-left entry.

![Training weights times Feature gives Training mean](../diagrams/matrix/29_leakage.svg)

$$
\begin{bmatrix}1/2&1/2&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\\90\end{bmatrix}=\begin{bmatrix}3\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (1/2)(4) + (0)(90)=3$. The training mean is three. Global fitting gives 32. A held-out extreme would change all training coordinates under global fitting.

### How sensitive is the training mean to a held-out row?

Differentiate the weighted mean with respect to a held-out coordinate j.

$$
\partial\mu_T/\partial x_j=a_j=0,\qquad \partial\mu_{\rm all}/\partial x_j=1/n\tag{4}
$$

Changing the last worked value by 30 moves the global mean by ten but leaves the proper mean fixed.

## 4. Does leakage always improve the score?

No. Its direction varies. The issue is that the evaluation no longer reproduces the intended prediction conditions.

### Why run a shuffled-label check?

Strong performance after label shuffling can indicate leakage or a broken evaluation. A chance result alone cannot certify safety.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Isolation boundary | what is held out | information shared | evaluation unlike deployment |

**Strength.** Makes model comparisons reproducible.

**Assumptions and limitations.** A clean split cannot fix a proxy for the target created downstream.

**Time and space.** A pipeline refits each transform K times for K folds. Index masks take $O(n)$ space per fold.

| Method or check | How to use it |
|---|---|
| **Target leakage** | Remove outcomes and post-outcome proxies. |
| **Preprocessing leakage** | Fit statistics in folds. |
| **Entity leakage** | Group duplicate and related rows. |
| **Time leakage** | Respect release times. |
| **Selection leakage** | Keep final data out of all choices. |

## 6. Experiment

Change test values by a large constant and refit on unchanged training data. Compare a properly fitted scaler to an intentionally contaminated reference.

<details>
<summary>Worked solution</summary>

The correct fitted statistics must be identical before and after perturbation.

</details>

## 7. Problem set

1. Does leakage always improve the score?
2. Why run a shuffled-label check?
3. Change test values by a large constant and refit on unchanged training data. Compare a properly fitted scaler to an intentionally contaminated reference.

[Open the problem set](../notebooks/29_leakage.ipynb) · [Categorical Encoding](../notes/09_encoding.md) · [Aggregation and Group Features](../notes/20_group_features.md) · [Specialized Cross-Validation](../notes/31_specialized_cv.md)

Further reading · [Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) · [Pipeline](https://scikit-learn.org/stable/modules/compose.html)
