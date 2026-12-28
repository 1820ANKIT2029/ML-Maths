# 04.4.b · Parzen Windows

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/34_parzen_windows.ipynb)

## 1. What happens when two counting windows overlap?

Two observations cast equal-width rectangular bumps onto a number line. Counting both in the overlap may look like counting probability twice.

A Parzen window estimates local density from observations inside a moving region.

```text
window 1   [ 0    1 ]            4     count 2
window 2     0  [ 1     ]        4     count 1
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $h$ | Half side length |
| $V$ | Volume $(2h)^d$ |
| $M$ | Binary membership matrix $q\times n$ |
| $u_a$ | Center of window $a$ |

$$
M_{ai}=\mathbf1[\max_j|u_{aj}-X_{ij}|\le h]\qquad\tag{1}
$$

The maximum absolute coordinate difference is the distance in the infinity norm. A query includes a row only if every coordinate lies within the half-width. Overlapping query boxes may count the same row without violating normalization.

$$
\hat p=M\mathbf1_n/(nV)\qquad\tag{2}
$$

Each box captures empirical mass $\sum_i M_{ai}/n$. Dividing by its volume converts mass into average density. This is KDE with a rectangular kernel. For independent samples from a density continuous at $u$, let $p_h$ be the probability of the box around $u$. Its sample count is binomial with parameters $n,p_h$. Thus $E[\hat p(u)]=p_h/V\to p(u)$ as $h\to0$ by continuity. The variance is $p_h(1-p_h)/(nV^2)\le(p_h/V)/(nV)$, which tends to zero when $nh^d\to\infty$. Together these imply mean-square consistency. Validate bandwidth on unseen queries and track zero-density cases.

## 3. Integrating the window estimate

Each observation contributes height $1/(2nh)$ on an interval of width $2h$. Integration is linear even when intervals overlap.

$$
\int\hat p(u)\,du=\frac{1}{2nh}\sum_{i=1}^n\int_{x_i-h}^{x_i+h}1\,du=1.\qquad\tag{3}
$$

In $d$ dimensions the integral of each box indicator is $V$. Summing all $n$ contributions gives $nV/(nV)=1$, irrespective of overlap.

With centers 0 and 1 and half-width 1 there are three unit segments with heights $1/4,1/2,1/4$. Individual boundary points have zero length. Outside the union the estimate is exactly zero, so one uncovered validation point can make a log score negative infinity.

## 4. A worked example

![Box membership multiplied by Ones gives Counts.](../diagrams/34_parzen_windows.svg)

Find entry $(1,1)$ of **Counts**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1&0\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\1\end{bmatrix}=\begin{bmatrix}2\\1\end{bmatrix}\qquad\tag{4}
$$

For data 0, 1 and 4 with $h=0.6$, windows centered at 0.5 and 1.5 contain 2 and 1 samples. Their densities are $2/3.6$ and $1/3.6$.

## 5. Algorithm and assumptions

1. Choose a box half-width h.
2. Count training rows inside each query box.
3. Divide counts by sample size and box volume.

**When to use it.** Low-dimensional local counting with a meaningful physical radius. The box geometry represents local similarity.

**A point to watch.** Using $h^d$ instead of $(2h)^d$ when $h$ is a half-width misnormalizes the density.

## 6. Experimental design

**Preprocessing Required:** Use common measurement units and finite inputs. A density changes with units, so compare models on the same scale.

**Evaluation design:** Fit each candidate density on training folds. Compare $\frac1m\sum_{i=1}^m\log p(x_i)$ on $m$ excluded rows. Larger values mean more predictive probability density.

**Sanity Check:** Measure the share of held-out rows with no neighbors. Report any log floor explicitly.

**Question for the experiment.** How many validation points fall outside every window? Explain how the numerical floor affects the comparison.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Half-width | Window size | Empty regions | Blurred modes |
| Dimension | Volume growth | Omits coordinates | Sparse windows |

**Strengths (Pros):**

- Exact local counts
- Simple normalization

**Weaknesses (Cons):**

- Discontinuous density
- Zero likelihood outside support

**Time & Space Complexity:** Store input in $O(nd)$ time and space. Direct evaluation costs $O(nd)$ per query and $O(n)$ extra mask entries.

</details>

## 7. Problems

1. What is the area of a two-dimensional box with half-width 0.5?
2. Prove normalization for overlapping intervals and generalize the argument to boxes of volume $V$.
3. Integrate the two-window example exactly by evaluating each constant segment at its midpoint.

<details>
<summary>Solution to problem 1</summary>

Each side has length 1, so the area is 1.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/34_parzen_windows.ipynb) · [Kernel Density Estimation (KDE)](33_kde.md) · [Gaussian Mixture Density](35_gaussian_mixture.md)
