# 04.1.a.iii · K-Medians

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/03_k_medians.ipynb)

## 1. Does turning the coordinate axes change a center?

A taxi crosses a rectangular street grid. A diagonal journey must be paid for in horizontal and vertical blocks. Changing the axes changes which journeys count as short.

K-medians represents each cluster by coordinate-wise middle values.

```text
1  2  3                         30
   [--]     ^
  medians   mean = 9
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $C$ | Centers of shape $k\times d$ |
| $Z$ | One-hot memberships of shape $n\times k$ |
| $z_i$ | Assigned center index |
| $a$ | Feature index |

$$
z_i=\arg\min_j\sum_a|X_{ia}-C_{ja}|\qquad\tag{1}
$$

The same assignment $z_i$ is used for all features of observation $i$. Coordinate $a$ contributes the absolute difference $|X_{ia}-C_{z_i a}|$. The assignment compares sums across coordinates, while the update handles one coordinate at a time.

$$
J=\sum_{i,a}|(X-ZC)_{ia}|\qquad\tag{2}
$$

For one coordinate try value $t$. Each observation below $t$ adds slope $+1$ to the cost and one above adds $-1$. If $l$ observations are below $t$, $u$ above and $e$ equal to it, each tied absolute value has subgradient interval $[-1,1]$. The total interval $[l-u-e,l-u+e]$ contains zero exactly when neither $l$ nor $u$ exceeds half the sample size. Convexity makes this condition sufficient. Thus $C_{ja}$ is a median. With an even count any point between the two middle values minimizes that term.

## 3. A rotation that changes the answer

Consider $(0,0),(2,0),(0,2)$. Their coordinate median is the origin. Rotate the observations counterclockwise through $45^\circ$ with

$$
R=\frac1{\sqrt2}\begin{bmatrix}1&-1\\1&1\end{bmatrix}.\qquad\tag{3}
$$

The rotated points are $(0,0),(\sqrt2,\sqrt2),(-\sqrt2,\sqrt2)$. Their coordinate median is $(0,\sqrt2)$. Applying $R^\top$ gives $(1,1)$ in the original coordinates. Its original total Manhattan distance is 6 versus 4 at the origin. A coordinate median depends on what each axis means.

## 4. A worked example

![Differences multiplied by Values gives From median 2.](../diagrams/03_k_medians.svg)

Find entry $(3,1)$ of **From median 2**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&-1&0&0\\0&-1&1&0\\0&-1&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\\3\\30\end{bmatrix}=\begin{bmatrix}-1\\1\\28\end{bmatrix}\qquad\tag{4}
$$

At 2 the absolute deviations total $1+0+1+28=30$. At the mean 9 they total 42. The median interval is $[2,3]$.

## 5. Algorithm and assumptions

1. Initialize k locations.
2. Assign by Manhattan distance.
3. Replace each coordinate by its group median.

**When to use it.** Numeric data with occasional spikes and meaningful absolute differences. Coordinate units and axes are meaningful.

**A point to watch.** A coordinate median can be a point never observed.

## 6. Experimental design

**Preprocessing Required:** Choose comparable units before computing distances. Impute missing features before building neighborhoods.

**Evaluation design:** Fit each partition on the observed sample. Compare labels on shared rows of two independent subsamples using adjusted Rand index. Check coverage before interpreting agreement. No labels are used for fitting.

**Sanity Check:** Move one extreme point and compare the mean and median shifts.

**Question for the experiment.** Which group count gives stable partitions? Would a rotation leave your evidence unchanged? Try the same settings after rotating the input.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| k | Groups | Overly broad | Tiny groups |
| Restarts | Initial fits | Local minima | More time |

**Strengths (Pros):**

- Robust center
- Simple L1 geometry

**Weaknesses (Cons):**

- Axis dependent
- Can have many minimizers

**Time & Space Complexity:** With sorting, each pass costs $O(nkd+dn\log n)$ time and $O(nk+nd)$ space. A query costs $O(kd)$.

</details>

## 7. Problems

1. What happens to the best center if 30 becomes 300?
2. Construct a rotation for which taking coordinate medians and rotating give different answers.
3. Rotate the triangle, compute its median and undo the rotation. Check that the mean survives the same round trip.

<details>
<summary>Solution to problem 1</summary>

The middle two values stay 2 and 3, so the entire minimizing interval is unchanged.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/03_k_medians.ipynb) · [K-Medoids (PAM)](02_k_medoids.md) · [CLARANS](04_clarans.md)
