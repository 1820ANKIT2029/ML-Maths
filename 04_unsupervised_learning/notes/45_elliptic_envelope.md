# 04.6.d · Elliptic Envelope

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/45_elliptic_envelope.ipynb)

## 1. Should changing the units of two sensors change an alarm?

A device reports temperature and pressure. A second device sends invertible linear combinations of the same measurements. Which observations should still appear extreme?

Elliptic Envelope fits a robust center and covariance and flags large adjusted distances.

```text
raw offsets    (4,0)       (0,3)
whitened       (2,0)       (0,3)
distance^2       4           9      cutoff 6
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $\mu$ | Robust center $d$-vector |
| $\Sigma$ | Positive definite scatter $d\times d$ |
| $R$ | Centered rows $X-\mathbf1\mu^\top$ |
| $\tau$ | Alarm cutoff |

$$
s(x)=(x-\mu)^\top\Sigma^{-1}(x-\mu)\qquad\tag{1}
$$

Diagonalizing $\Sigma$ shows how each principal direction contributes. A displacement of size $u$ along an axis of variance $\lambda$ contributes $u^2/\lambda$. Thus a deviation in a quiet direction can matter more than a larger deviation in a noisy one.

$$
s=\operatorname{diag}(R\Sigma^{-1}R^\top),\qquad \text{flag if }s_i>\tau\qquad\tag{2}
$$

A Gaussian negative log density at fixed parameters is a constant plus $s/2$. Use robust subset fitting to avoid outlier-inflated scatter. Factor $\Sigma=LL^\top$ and solve $Lu=x-\mu$. Then $s=u^\top u$. Set a high quantile of independent reference scores as the cutoff. If $x\sim\mathcal N(\mu,\Sigma)$ with known parameters, then $u=L^{-1}(x-\mu)$ is Gaussian with mean zero and covariance $L^{-1}\Sigma L^{-\top}=I$. Its coordinates are independent standard normals, so $s$ has a chi-square distribution with $d$ degrees of freedom. Estimated parameters change the calibration.

## 3. Invariance of the quadratic score

Let $y=Ax+b$ with invertible $A$. The transformed center and covariance are $A\mu+b$ and $A\Sigma A^\top$. Writing $r=x-\mu$ and assuming invertible covariance gives

$$
(Ar)^\top(A\Sigma A^\top)^{-1}(Ar)=r^\top A^\top A^{-\top}\Sigma^{-1}A^{-1}Ar=r^\top\Sigma^{-1}r.\qquad\tag{3}
$$

The offset cancels during centering. If $A$ is singular, a nonzero displacement in its nullspace vanishes in the transformed data and the transformed covariance has no inverse. The score is invariant when estimates transform accordingly. Adding a fixed multiple of the identity in both coordinate systems generally breaks this equality.

## 4. A worked example

![Whitening multiplied by Residuals gives Whitened.](../diagrams/45_elliptic_envelope.svg)

Find entry $(2,2)$ of **Whitened**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1/2&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}4&0\\0&3\end{bmatrix}=\begin{bmatrix}2&0\\0&3\end{bmatrix}\qquad\tag{4}
$$

With variances 4 and 1, displacements along the two axes have standardized lengths 2 and 3. Their squared distances are 4 and 9. A threshold of 6 flags only the latter.

## 5. Algorithm and assumptions

1. Estimate robust location and scatter.
2. Whiten deviations using that scatter.
3. Set a cutoff on squared distance.

**When to use it.** A single approximately Gaussian reference cloud. A dominant elliptical population exists with enough independent data.

**A point to watch.** A rare but valid second cluster can be outside the ellipse.

## 6. Experimental design

**Preprocessing Required:** Keep numeric units consistent. Fit any standardization only on the reference sample.

**Evaluation design:** Fit the score on reference observations, then set the alarm threshold using separate calibration rows. Measure false alarms and detection on a third sample. Larger lab scores indicate greater abnormality.

**Sanity Check:** Plot raw features and compare contours at two support fractions.

**Question for the experiment.** How sensitive are the calibrated alarms to the chosen support fraction? Which observations influence the fitted shape?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Support fraction | Robust subset | Ill conditioning | Outlier influence |
| Alarm quantile | Coverage | Overflags | Misses unusual rows |

**Strengths (Pros):**

- Uses correlations
- Explainable distance

**Weaknesses (Cons):**

- Single ellipse
- Singular high-dimensional scatter

**Time & Space Complexity:** Each dense robust candidate update takes $O(nd^2+d^3)$ time and $O(nd+d^2)$ space. A cached distance costs $O(d^2)$.

</details>

## 7. Problems

1. Why does an offset of four in the first coordinate score below three in the second?
2. Prove affine invariance and identify the role of invertibility.
3. Apply a shear and a scale change. Compare squared Mahalanobis distances and Euclidean distances before and after.

<details>
<summary>Solution to problem 1</summary>

The first standard deviation is two. Its standardized displacement is only two, compared with three on the second coordinate.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/45_elliptic_envelope.ipynb) · [Local Outlier Factor (LOF)](44_lof.md) · [COPOD](46_copod.md)
