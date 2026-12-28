# 12.15a–d · Diagnosing Underfitting and Overfitting

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/47_fit_diagnostics.md) · [Lecture](../lectures/47_fit_diagnostics.md) · [Notebook](../notebooks/47_fit_diagnostics.ipynb)

**Syllabus coverage.** Overfitting & Underfitting (Detection & Remedies)

## 1. What experiment would tell us whether more training data will help?

High training and validation errors suggest the current recipe cannot capture the signal, or optimization has stalled. Low training error and substantially worse validation error suggest sensitivity to the training set. Inspect both curves against a meaningful baseline.

![Diagnosing Underfitting and Overfitting · Depth three minimizes validation error in this example. Deeper trees mainly improve their fit to observed cases.](../diagrams/47_fit_diagnostics.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $M$ | K by n indicator of validation membership |
| $E$ | K by n squared residuals, each row from a different fold fit |
| $T$ | training membership for complementary folds |
| $d_V,d_T$ | validation and training sizes by fold |
| $g$ | K-vector of validation minus training losses |

$$
E_{ki}=(y_i-\hat f_k(x_i))^2,\qquad T=\mathbf1_K\mathbf1_n^\top-M\tag{1}
$$

The fitted function for fold k sees only training members. Elementwise multiplication $\odot$ masks each loss. Row sums divided by positive membership counts give comparable fold means.

$$
r(A)=\operatorname{diag}(A\mathbf1_n)^{-1}(A\odot E)\mathbf1_n,\qquad g=r(M)-r(T)\tag{2}
$$

Use $A=M$ or $T$, so $d_V=M\mathbf1_n$ and $d_T=T\mathbf1_n$. A small gap can coexist with poor predictions. Match evaluation mode, data scale and loss definitions before interpreting the gap.

## 3. A worked example

Multiply **Train and validation losses** by **Gap contrast**. Predict the shape of **Generalization gaps** and compute its top-left entry.

![Train and validation losses times Gap contrast gives Generalization gaps](../diagrams/matrix/47_fit_diagnostics.svg)

$$
\begin{bmatrix}9/10&1\\3/10&2/5\\1/100&7/10\end{bmatrix}\quad\times\quad\begin{bmatrix}-1\\1\end{bmatrix}=\begin{bmatrix}1/10\\1/10\\69/100\end{bmatrix}\tag{3}
$$

The first entry is $(9/10)(-1) + (1)(1)=1/10$. The first two settings have equal gaps of 0.1. Only the second predicts well relative to the other candidates. The final gap is 0.69.

### What happens to the best possible training error in nested classes?

Each candidate in the smaller class is feasible in the larger one. The larger infimum is at most each such loss and hence at most their infimum, even if no optimum is attained.

$$
\mathcal H_1\subseteq\mathcal H_2\ \Longrightarrow\ \inf_{h\in\mathcal H_2}\hat R(h)\le\inf_{h\in\mathcal H_1}\hat R(h)\tag{4}
$$

Here $\hat R$ is the same empirical loss on the same examples. Finite optimization or a different penalty can break the observed trend.

## 4. Does a negative gap prove leakage?

No. Validation may be easier by chance. Training-time augmentation, dropout or penalties can also make the reported training objective larger.

### What if both curves plateau high?

Check label quality, target noise, solver convergence and missing predictors. Simply increasing sample size may leave systematic errors unchanged.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Tree depth | partition complexity | misses interactions | fits noise in small leaves |

**Strength.** Joint curves distinguish different patterns of failure.

**Assumptions and limitations.** Distribution shift and leakage can distort the gap.

**Time and space.** For m capacities and K splits train $mK$ models. Store $O(mK)$ aggregate scores. Tree inference takes time proportional to depth.

| Method or check | How to use it |
|---|---|
| **Underfit signal** | Compare both losses to a simple baseline and a plausible noise floor. |
| **Optimization check** | Inspect convergence and fit a small clean subset. |
| **Underfit remedies** | Improve features, allow interactions or reduce excessive shrinkage. |
| **Overfit signal** | Watch validation worsen while training improves. |
| **Overfit remedies** | Limit depth, require larger leaves, regularize or obtain more independent examples. |
| **Data audit** | Check duplicated entities, distribution shifts and inconsistent scoring. |

## 6. Experiment

Sweep tree depth on matched folds. Compare train and validation MSE, then assess the chosen depth once.

<details>
<summary>Worked solution</summary>

Inspect whether the validation minimum occurs before the training minimum. A flat minimum favors a simpler model when costs matter.

</details>

## 7. Problem set

1. Does a negative gap prove leakage?
2. What if both curves plateau high?
3. Sweep tree depth on matched folds. Compare train and validation MSE, then assess the chosen depth once.

[Open the problem set](../notebooks/47_fit_diagnostics.ipynb) · [Cross-Validation Best Practices](../notes/32_cv_practice.md) · [Bias, Variance and Modern Learning Curves](../notes/46_bias_variance.md) · [Regularization and Implicit Bias](../notes/49_regularization.md)

Further reading · [Curves](https://scikit-learn.org/stable/modules/learning_curve.html) · [Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
