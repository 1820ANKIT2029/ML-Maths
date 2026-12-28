# 08.3j · Test-Time Augmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/38_test_time_augmentation.md) · [Lecture](../lectures/38_test_time_augmentation.md) · [Notebook](../notebooks/38_test_time_augmentation.ipynb)

### 1. The Big Picture (What & Why)

**When should averaging several views of the same image improve a prediction?**

Test-time augmentation (TTA) evaluates a frozen model on transformed views. For a label map, align predictions back to the original coordinates before averaging. For a class invariant to the transform, probabilities can be averaged directly.

### 2. How It Works (Intuition & Algorithm)

~~~text
create views
   |
   +--> frozen predictions
   |
   +--> undo spatial changes
   |
   +--> aggregate scores
~~~

Create label-preserving views at inference. Undo spatial transformations on each prediction, track which pixels have valid support and average only aligned results. Evaluate the combined model against one untransformed pass.

### 3. Visual / Diagram

![Original probabilities → Reflected probabilities → Align before averaging](../diagrams/38_test_time_augmentation.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Use **Inverse flip** as the left matrix and **Flipped prediction** as the right. Predict the shape of **Aligned prediction** and compute the top-left entry.

![Inverse flip times Flipped prediction gives Aligned prediction](../diagrams/matrix/38_test_time_augmentation.svg)

$$
\begin{bmatrix}0&0&1\\0&1&0\\1&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1/10\\1/5\\9/10\end{bmatrix}=\begin{bmatrix}9/10\\1/5\\1/10\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1/10) + (0)(1/5) + (1)(9/10)=9/10$. The restored row order gives probabilities 0.9, 0.2 and 0.1. Averaging the original and unaligned versions would flatten both outer pixels to 0.5.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Number of views | ensemble size | limited coverage | costly redundant passes |

**Strength.** A frozen model can benefit from complementary observations.

**Assumptions and limitations.** A transform that changes the correct label can hurt accuracy. Compare with the unaugmented baseline.

**Time and space.** With $k$ views of inference cost $C$, work is $O(kC)$. Streaming averages need one prediction grid plus model memory.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare direct averaging against inverse-aligned averaging for a reflected probability profile. Measure variance reduction versus correlation.

**Sanity check.** Unaligned averaging blurs the peak. A perfectly correlated pair has no variance reduction.

[Open the problem set](../notebooks/38_test_time_augmentation.ipynb)

### 7. Interview / Exam One-Liners & Connections

**When does a transformed view add no information?**

<details>
<summary>Worked answer</summary>

For exact equivariance $f(Tx)=Tf(x)$. Then $T^{-1}f(Tx)=f(x)$ at every site. Averaging exact copies leaves the result unchanged.

</details>

**Related topics.** [Geometric Augmentation](../notes/29_geometric_augmentation.md) · [AugMix](../notes/33_augmix.md)

Further reading · [Test-Time Augmentation](https://arxiv.org/abs/2011.11156)
