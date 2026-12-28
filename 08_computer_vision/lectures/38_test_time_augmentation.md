# 08.3j · Test-Time Augmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/38_test_time_augmentation.md) · [Lecture](../lectures/38_test_time_augmentation.md) · [Notebook](../notebooks/38_test_time_augmentation.ipynb)

**Syllabus coverage.** Test-Time Augmentation (TTA)

## 1. When should averaging several views of the same image improve a prediction?

Test-time augmentation (TTA) evaluates a frozen model on transformed views. For a label map, align predictions back to the original coordinates before averaging. For a class invariant to the transform, probabilities can be averaged directly.

![Original probabilities → Reflected probabilities → Align before averaging](../diagrams/38_test_time_augmentation.svg)

Create label-preserving views at inference. Undo spatial transformations on each prediction, track which pixels have valid support and average only aligned results. Evaluate the combined model against one untransformed pass.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $x$ | input image |
| $T_i$ | view transform |
| $P_i$ | predicted pixel probabilities |
| $R_i$ | inverse spatial alignment |
| $w_i$ | nonnegative view weight |
| $m_i$ | validity mask on the original grid |
| $u$ | original pixel index |
| $Q_i,\bar P$ | aligned probabilities and their weighted mean |
| $k,\bar e$ | number of views and mean error |
| $\sigma^2,\rho$ | common error variance and pairwise correlation |

$$
Q_i=R_iP_i,\qquad \bar P_{u:}=\frac{\sum_i w_i m_i(u)Q_{i,u:}}{\sum_i w_i m_i(u)}\tag{1}
$$

Here $u$ indexes an original pixel. Require positive coverage. For a permutation such as a horizontal flip $R_i=T_i^\top$. A crop needs explicit support masks. For $k$ equally weighted scalar prediction errors with common variance $\sigma^2$ and pairwise correlation $\rho$, expand the variance of their mean.

$$
\operatorname{Var}(\bar e)=\frac{k\sigma^2+k(k-1)\rho\sigma^2}{k^2}=\sigma^2\left(\rho+\frac{1-\rho}{k}\right)\tag{2}
$$

There are $k$ diagonal covariance terms and $k(k-1)$ off-diagonal ones. For $k>1$ and positive variance, nonnegative variance of the mean requires $\rho\ge-1/(k-1)$. Nonnegative variance of a pairwise difference gives $2\sigma^2(1-\rho)\ge0$, hence $\rho\le1$. Positive correlation limits variance reduction. Bias need not disappear, so select transformations and aggregation rules on validation images before final scoring.

## 3. A worked example

Use **Inverse flip** as the left matrix and **Flipped prediction** as the right. Predict the shape of **Aligned prediction** and compute the top-left entry.

![Inverse flip times Flipped prediction gives Aligned prediction](../diagrams/matrix/38_test_time_augmentation.svg)

$$
\begin{bmatrix}0&0&1\\0&1&0\\1&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1/10\\1/5\\9/10\end{bmatrix}=\begin{bmatrix}9/10\\1/5\\1/10\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1/10) + (0)(1/5) + (1)(9/10)=9/10$. The restored row order gives probabilities 0.9, 0.2 and 0.1. Averaging the original and unaligned versions would flatten both outer pixels to 0.5.

## 4. When does a transformed view add no information?

For exact equivariance $f(Tx)=Tf(x)$. Then $T^{-1}f(Tx)=f(x)$ at every site. Averaging exact copies leaves the result unchanged.

### Does every extra view contribute the same benefit?

At correlation 0.5 the variance ratio for two views is $0.5+0.5/2=0.75$. Eight views give $0.5+0.5/8=0.5625$. Even an unbounded number of such correlated views cannot go below one half under the equal-variance model.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Number of views | ensemble size | limited coverage | costly redundant passes |

**Strength.** A frozen model can benefit from complementary observations.

**Assumptions and limitations.** A transform that changes the correct label can hurt accuracy. Compare with the unaugmented baseline.

**Time and space.** With $k$ views of inference cost $C$, work is $O(kC)$. Streaming averages need one prediction grid plus model memory.

## 6. Experiment

Compare direct averaging against inverse-aligned averaging for a reflected probability profile. Measure variance reduction versus correlation.

<details>
<summary>Interpret the diagnostic</summary>

Unaligned averaging blurs the peak. A perfectly correlated pair has no variance reduction.

</details>

## 7. Problem set

1. When does a transformed view add no information?
2. Use **Inverse flip** as the left matrix and **Flipped prediction** as the right. Predict the shape of **Aligned prediction** and compute the top-left entry.
3. Compare direct averaging against inverse-aligned averaging for a reflected probability profile. Measure variance reduction versus correlation.

[Open the problem set](../notebooks/38_test_time_augmentation.ipynb) · [Geometric Augmentation](../notes/29_geometric_augmentation.md) · [AugMix](../notes/33_augmix.md)

Further reading · [Test-Time Augmentation](https://arxiv.org/abs/2011.11156)
