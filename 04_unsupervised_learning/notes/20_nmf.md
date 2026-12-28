# 04.2.i · Non-negative Matrix Factorization (NMF)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/20_nmf.ipynb)

## 1. Can a missing part reappear during training?

A parts model starts with a feature absent from one basis pattern. Even when the residual demands that feature, the choice of update can keep it absent forever.

NMF represents each nonnegative row by adding nonnegative parts.

```text
2 x [1 0 1]  +  1 x [0 2 1]  =  [2 2 3]
    part A          part B        row 1
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $W$ | Row exposures $n\times r$ |
| $H$ | Basis parts $r\times d$ |
| $r$ | Chosen rank |
| $\odot,\oslash$ | Entrywise multiplication and division |

$$
\hat X=WH,\qquad W,H\ge0\qquad\tag{1}
$$

Each prediction $\hat X_{ij}=\sum_a W_{ia}H_{aj}$ adds nonnegative contributions. With $W$ fixed, a column of $H$ solves a nonnegative least-squares problem. Jointly fitting both factors is nonconvex.

$$
J=\tfrac12\|X-WH\|_F^2\qquad\tag{2}
$$

Differentiating in $H$ gives $W^\top WH-W^\top X$. An elementwise step scaled by $H\oslash(W^\top WH)$ yields $H\leftarrow H\odot(W^\top X)\oslash(W^\top WH)$. Likewise $W\leftarrow W\odot(XH^\top)\oslash(WHH^\top)$. For a strictly positive column $h$ with positive denominators put $G=W^\top W$ and $D=\operatorname{diag}((Gh)_j/h_j)$. Since $G$ has nonnegative entries,

$$
v^\top(D-G)v=\tfrac12\sum_{j,k}G_{jk}h_jh_k(v_j/h_j-v_k/h_k)^2\ge0.
$$

For this column, replacing the exact quadratic curvature $G$ by $D$ therefore bounds the loss change from above. Its minimizing step is $-D^{-1}W^\top(Wh-x)$, exactly the displayed multiplicative update. The new code is nonnegative, and the upper bound cannot exceed its value zero at a zero step. The same argument applies to rows of $W$ with $H$ fixed. Safeguard zero denominators. Coordinate descent also solves the alternating nonnegative problems.

## 3. Zero locking

For one data column $x$ write $h$ for the nonnegative code. The gradient is $g=W^\top(Wh-x)$. At a constrained optimum a zero coordinate must have $g_j\ge0$, since a small positive move is feasible. But the multiplicative update

$$
h_j^+=h_j\frac{(W^\top x)_j}{(W^\top Wh)_j}\qquad\tag{3}
$$

keeps $h_j=0$ whenever the denominator is positive, regardless of the gradient. For $W=(1,1)$, $x=2$, $h=(0,1)^\top$ the first gradient is negative. A projected gradient step can activate it. This explains why positive initialization matters for multiplicative updates.

## 4. A worked example

![Exposures multiplied by Parts gives Reconstruction.](../diagrams/20_nmf.svg)

Find entry $(2,2)$ of **Reconstruction**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}2&1\\0&3\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0&1\\0&2&1\end{bmatrix}=\begin{bmatrix}2&2&3\\0&6&3\end{bmatrix}\qquad\tag{4}
$$

The first row is twice the first part plus one copy of the second, giving $(2,2,3)$. The second uses the second part alone. Scaling a part and inversely scaling its exposures leaves the product unchanged.

## 5. Algorithm and assumptions

1. Initialize nonnegative factors.
2. Fit exposures with parts fixed.
3. Fit parts with exposures fixed and repeat.

**When to use it.** Term frequencies, intensities and parts-based images. Data are naturally nonnegative and additive.

**A point to watch.** Mean centering can violate nonnegativity.

## 6. Experimental design

**Preprocessing Required:** Preserve the zero point and nonnegativity. Scale columns by positive training maxima only.

**Evaluation design:** For each fold, learn the representation on training rows and freeze it on validation rows. Compare pairwise distance distortion for projection, absolute source correlation for ICA, log likelihood for factor analysis and reconstruction error otherwise.

**Sanity Check:** Compare reconstruction errors and inspect basis rows.

**Question for the experiment.** Which ranks improve validation reconstruction? Do the extra components correspond to distinct parts?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Rank | Parts | Blends patterns | Duplicate parts |
| Penalty | Factor sizes | Noisy loadings | All zeros |

**Strengths (Pros):**

- Additive explanation
- Nonnegative output

**Weaknesses (Cons):**

- Local minima
- Scale ambiguity

**Time & Space Complexity:** One alternating pass costs $O(ndr+(n+d)r^2)$ and $O((n+d)r)$ factor space. Scoring a new row needs iterative nonnegative fitting.

</details>

## 7. Problems

1. Can doubling a basis row leave every prediction unchanged?
2. Find a zero entry with negative gradient that stays zero through a multiplicative step.
3. Compare one multiplicative update with one projected step and inspect the first coordinate.

<details>
<summary>Solution to problem 1</summary>

Yes. Divide its matching exposure column by two. Every contribution to the product is preserved.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/20_nmf.ipynb) · [Independent Component Analysis (ICA)](19_ica.md) · [Singular Value Decomposition (SVD / Truncated SVD)](21_svd.md)
