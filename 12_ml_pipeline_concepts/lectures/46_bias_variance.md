# 12.14a–c · Bias, Variance and Modern Learning Curves

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/46_bias_variance.md) · [Lecture](../lectures/46_bias_variance.md) · [Notebook](../notebooks/46_bias_variance.ipynb)

**Syllabus coverage.** Bias-Variance Tradeoff (Decomposition, Double Descent, Grokking, Diagnostics, Management)

## 1. Why can a flexible model fit every training point and still predict well or poorly?

Fix a prediction location and imagine collecting many training datasets. A model can miss systematically or fluctuate from one sample to the next. Even perfect knowledge of the mean cannot predict fresh random noise.

![Bias, Variance and Modern Learning Curves · In this example flexibility reduces systematic error but increases sensitivity to the sample. The sum can have an interior minimum.](../diagrams/46_bias_variance.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $f$ | conditional mean of Y at the fixed input x |
| $\varepsilon,\sigma^2$ | fresh zero-mean noise and its conditional variance |
| $h_D$ | prediction at x from training sample D |
| $\mu$ | average prediction over training samples |
| $P$ | n locations by B repeated fits of predictions |
| $H$ | B by B centering matrix |

$$
\mathbb E_{D,\varepsilon}[(f+\varepsilon-h_D)^2]=(f-\mu)^2+\mathbb E_D[(h_D-\mu)^2]+\sigma^2\tag{1}
$$

Write the error as $(f-\mu)+(\mu-h_D)+\varepsilon$. The last two terms have mean zero and fresh noise is independent of the fit conditional on x. All three cross terms vanish in expectation. For an empirical distribution of B fits, center each row of P.

$$
H=I_B-\mathbf1\mathbf1^\top/B,\quad \bar p=P\mathbf1/B,\quad v=\operatorname{diag}(PHH^\top P^\top)/B\tag{2}
$$

The identity matrix is $I_B$. The diagonal extracts squared row norms of centered predictions and v contains empirical variances. Divide by B for the exact empirical decomposition. Use B minus one for an unbiased sample variance under independent replicates.

## 3. A worked example

Multiply **Predictions** by **Centering matrix**. Predict the shape of **Centered fits** and compute its top-left entry.

![Predictions times Centering matrix gives Centered fits](../diagrams/matrix/46_bias_variance.svg)

$$
\begin{bmatrix}1&3\\4&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&-1/2\\-1/2&1/2\end{bmatrix}=\begin{bmatrix}-1&1\\0&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/2) + (3)(-1/2)=-1$. The first location has mean two and variance one. The second has mean four and zero variance. If its truth is three it still has squared bias one.

### Can averaging eliminate variance?

Suppose B predictors have equal variance v and equal pairwise correlation $\rho$. Add the B variances and all ordered cross-covariances, then divide by the squared ensemble size.

$$
\operatorname{Var}(\bar h)=\frac{Bv+B(B-1)\rho v}{B^2}=v\left(\rho+\frac{1-\rho}{B}\right)\tag{4}
$$

Uncorrelated fits reduce variance by a factor of B. Highly correlated fits retain a large common component.

## 4. Does variance necessarily rise forever with model size?

No. Double descent describes a possible second improvement beyond the interpolation threshold. Its presence depends on data, model and fitting rule.

### How is grokking different from double descent?

Grokking describes delayed improvement in generalization long after training accuracy saturates on some tasks. Double descent concerns a nonmonotone test error curve, often plotted against model size.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Capacity | range of learnable functions | large approximation error | unstable interpolation in some regimes |

**Strength.** Separates systematic error from instability under squared loss.

**Assumptions and limitations.** A single train–validation gap cannot identify either term exactly.

**Time and space.** B fits cost B times the training work. Storing predictions costs $O(nB)$ space. Row-wise running moments need only $O(n)$.

| Method or check | How to use it |
|---|---|
| **Decomposition** | Separate squared bias, variance and irreducible noise. |
| **Double descent** | Inspect both sides of the interpolation threshold. |
| **Grokking** | Track delayed validation gains along training time. |
| **Diagnostics** | Repeat data generation when the underlying function is known. |
| **Management** | Adjust features or capacity for bias and data, shrinkage or averaging for variance. |

## 6. Experiment

Fit polynomial models to repeated noisy samples on a fixed design. Recover the empirical decomposition on a clean grid.

<details>
<summary>Worked solution</summary>

Squared bias plus variance must equal clean mean squared error. Add noise variance only for fresh noisy targets.

</details>

## 7. Problem set

1. Does variance necessarily rise forever with model size?
2. How is grokking different from double descent?
3. Fit polynomial models to repeated noisy samples on a fixed design. Recover the empirical decomposition on a clean grid.

[Open the problem set](../notebooks/46_bias_variance.ipynb) · [Diagnosing Underfitting and Overfitting](../notes/47_fit_diagnostics.md) · [Generalization, Capacity and Distribution Shift](../notes/48_generalization.md) · [Regularization and Implicit Bias](../notes/49_regularization.md)

Further reading · [Bias](https://scikit-learn.org/stable/auto_examples/ensemble/plot_bias_variance.html) · [Descent](https://arxiv.org/abs/1812.11118) · [Grokking](https://arxiv.org/abs/2201.02177)
