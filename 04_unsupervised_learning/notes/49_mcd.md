# 04.6.h · Minimum Covariance Determinant

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/49_mcd.ipynb)

## 1. Does the tightest subset depend on the coordinate system?

One lab records position in meters while another changes both the axes and the units. We want the same records to define the central cloud.

MCD estimates location and covariance from the tightest sufficiently large subset.

```text
candidate H -> mean and covariance -> distances
     ^                                    |
     +------------ keep h nearest --------+
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $H$ | Subset of $h$ indices |
| $A_H$ | Centered $h\times d$ submatrix |
| $\mu_H$ | Subset average |
| $S_H$ | Subset covariance |
| $D_i$ | Squared Mahalanobis distance |

$$
S_H=A_H^\top A_H/h,\qquad \mu_H=X_H^\top\mathbf1_h/h\qquad\tag{1}
$$

The determinant is the product of the covariance eigenvalues, so minimizing it reduces the volume of the central scatter ellipsoid. A square root of the determinant is proportional to volume at any fixed distance threshold.

$$
\min_{|H|=h}\det S_H\qquad\tag{2}
$$

Assume $S_H$ is positive definite. Let $G$ contain the $h$ smallest values of $D_i=(x_i-\mu_H)^\top S_H^{-1}(x_i-\mu_H)$. Their average is at most the old subset's average $\operatorname{tr}(S_H^{-1}S_H)=d$. Write $\delta=\mu_G-\mu_H$. Expanding about $\mu_G$ cancels the cross terms because the new centered rows sum to zero. Hence

$$
\operatorname{tr}(S_H^{-1}S_G)+\delta^\top S_H^{-1}\delta
=\frac1h\sum_{i\in G}D_i\le d.
$$

The symmetric matrix $B=S_H^{-1/2}S_GS_H^{-1/2}$ has nonnegative eigenvalues with sum $\operatorname{tr}(S_H^{-1}S_G)\le d$. By the arithmetic-geometric mean inequality, $\det S_G/\det S_H=\det B\le(\operatorname{tr}B/d)^d\le1$. Thus this concentration step cannot increase the determinant. If $S_G$ is singular the bound still holds, but another inverse-based step is undefined. A fixed point need not minimize the determinant globally.

## 3. Why determinant ordering survives a change of units

For a candidate subset $H$, an invertible transformation $y=Ax+b$ changes its centered covariance from $S_H$ to $AS_HA^\top$. Multiplying determinants gives

$$
\det(AS_HA^\top)=\det(A)^2\det(S_H).\qquad\tag{3}
$$

The positive multiplier is the same for every candidate. Thus the collection of exact minimizing subsets is unchanged, including ties. A singular transformation can collapse all determinants to zero. An approximate subset search may also return different local choices.

## 4. A worked example

![Centered transpose multiplied by Subset rows gives Scatter sum.](../diagrams/49_mcd.svg)

Find entry $(1,1)$ of **Scatter sum**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}-1&1&0\\0&-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1&0\\1&-1\\0&1\end{bmatrix}=\begin{bmatrix}2&-1\\-1&2\end{bmatrix}\qquad\tag{4}
$$

Dividing by 3 gives a covariance with diagonal $2/3$ and off-diagonal $-1/3$. Its determinant is $4/9-1/9=1/3$. Compare raw determinants only at the same subset size.

## 5. Algorithm and assumptions

1. Select h rows with nonsingular covariance.
2. Compute adjusted distances for all rows.
3. Keep the h nearest and repeat from several starts.

**When to use it.** Robust low-dimensional scatter estimation. A full-rank uncontaminated subset with $h>d$ exists.

**A point to watch.** Reported final scatter may include consistency correction and reweighting after raw MCD.

## 6. Experimental design

**Preprocessing Required:** Keep numeric units consistent. Fit any standardization only on the reference sample.

**Evaluation design:** Fit the score on reference observations, then set the alarm threshold using separate calibration rows. Measure false alarms and detection on a third sample. Larger lab scores indicate greater abnormality.

**Sanity Check:** Compare raw support size and reweighted covariance against empirical covariance.

**Question for the experiment.** How does the support fraction change sensitivity to unusual observations? Compare recall at the calibrated cutoffs.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Support fraction | Subset size | Unstable scatter | Less robust |
| Starts | Search coverage | Local minima | Higher cost |

**Strengths (Pros):**

- Resists contamination
- Robust center

**Weaknesses (Cons):**

- Computational cost
- Singular if too few rows

**Time & Space Complexity:** One concentration step costs $O(nd^2+d^3+n\log n)$ time with sorting and $O(nd+d^2)$ storage. Cached query distance costs $O(d^2)$.

</details>

## 7. Problems

1. Why must the subset generally have more rows than dimensions?
2. Show that the rankings of candidate determinants survive an invertible affine transformation.
3. Enumerate every three-point subset of four planar points. Verify the common multiplier after transforming the points.

<details>
<summary>Solution to problem 1</summary>

After centering, its matrix has rank at most $h-1$. A nonsingular $d$-dimensional scatter requires $h-1\ge d$.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/49_mcd.ipynb) · [AutoEncoder-based Anomaly Detection](48_autoencoder_anomaly.md) · [ECOD](47_ecod.md)
