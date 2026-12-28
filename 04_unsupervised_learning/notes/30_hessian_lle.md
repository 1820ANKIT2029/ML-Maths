# 04.3.h · Hessian LLE

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/30_hessian_lle.ipynb)

## 1. What can a second difference see that a first difference misses?

Walk at equal intervals along a straight ramp. Its height changes at each step, but its slope stays fixed. A curvature penalty should accept the ramp and reject a bowl.

Hessian LLE finds coordinates with small local second derivatives.

```text
positions     -1   0   1
linear        -1   0   1    second difference 0
quadratic      1   0   1    second difference 2
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $r$ | Intrinsic dimension |
| $S_i$ | Patch selector of shape $k\times n$ |
| $Q_i$ | Local orthonormal quadratic columns after removing constant and linear terms |
| $Y$ | Global coordinates $n\times r$ |

$$
B_i=Q_i^\top S_i\qquad\tag{1}
$$

For an intrinsic dimension of two, the local quadratic columns are $u^2,uv,v^2$ in tangent coordinates $u,v$. An affine coordinate has no quadratic component. For a full-rank local design, write the quadratic columns as $H_i=F_iC_i+Q_iR_i$, where $F_i$ contains the constant and linear columns, $Q_i^\top F_i=0$, $Q_i^\top Q_i=I$ and $R_i$ is invertible. For local values $z=F_ia+H_ib$, $Q_i^\top z=R_ib$ vanishes exactly when $b=0$. Its squared norm depends on chart scaling. For arbitrary samples higher-order variation can also be orthogonal to $Q_i$.

$$
\min_{Y^\top Y=I,\ Y^\top\mathbf1=0}\sum_i\|B_iY\|_F^2\qquad\tag{2}
$$

A local Taylor expansion has constant, linear and quadratic terms. Only the quadratic part carries second derivatives. Fit tangent axes by local PCA and orthogonalize the $r(r+1)/2$ distinct quadratic monomials against the affine columns. The energy is $\operatorname{tr}(Y^\top M Y)$ for $M=\sum_iB_i^\top B_i$. Since $B_i\mathbf1=0$, the same constrained trace argument as in LLE selects the bottom $r$ modes on $\mathbf1^\perp$. The lab uses the Hessian LLE neighborhood estimator.

## 3. A one-dimensional Hessian

For step size $h>0$ and smooth function $f$, expand $f(s+h)$ and $f(s-h)$ around $s$. Odd powers cancel when added, and subtracting the center twice removes the constant.

$$
\frac{f(s-h)-2f(s)+f(s+h)}{h^2}=f''(s)+O(h^2).\qquad\tag{3}
$$

For $f(s)=a+bs+cs^2$ the answer is exactly $2c$. On irregular neighborhoods, projecting quadratic columns away from the constant and linear columns plays the same role. A center measurement error $\varepsilon$ contributes $-2\varepsilon/h^2$ to the estimate, so shrinking the spacing can amplify noise.

## 4. A worked example

![Second difference multiplied by Linear and square gives Curvature.](../diagrams/30_hessian_lle.svg)

Find entry $(1,2)$ of **Curvature**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&-2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1&1\\0&0\\1&1\end{bmatrix}=\begin{bmatrix}0&2\end{bmatrix}\qquad\tag{4}
$$

On coordinates $-1,0,1$ the linear column has zero second difference. The square has value 2, matching its second derivative at unit spacing. This is a one-dimensional illustration of the local operator.

## 5. Algorithm and assumptions

1. Estimate local tangent coordinates.
2. Orthogonalize quadratic features against affine ones.
3. Minimize summed curvature energy.

**When to use it.** Well-sampled locally flat intrinsic geometries. Local quadratic columns have full rank. The lab uses $k>1+r+r(r+1)/2$ for a margin beyond the minimum column count.

**A point to watch.** A three-point finite difference illustrates curvature but is not the full manifold algorithm.

## 6. Experimental design

**Preprocessing Required:** Choose units before computing distances. Check for duplicates and disconnected neighborhoods.

**Evaluation design:** These are joint embeddings $Y=F(X)$. Refit on the same rows at different settings and compare local rank preservation with trustworthiness. These are in-sample diagnostics, not a forecast for unseen rows.

**Sanity Check:** Compare two feasible neighborhood sizes and inspect collapsed regions.

**Question for the experiment.** Which neighborhood size yields a stable quadratic fit? Identify a visual symptom of neighborhoods spanning different turns.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighbors | Quadratic support | Underdetermined | Curved patch bias |
| Dimension | Tangent rank | Missing directions | Many quadratic terms |

**Strengths (Pros):**

- Targets curvature
- Local charts

**Weaknesses (Cons):**

- Noise-sensitive derivatives
- Needs large neighborhoods

**Time & Space Complexity:** With $p=1+r+r(r+1)/2$, local QR costs $O(nkp^2)$ after tangent estimation. Dense global solve costs $O(n^3)$ time and $O(n^2)$ storage. Joint embedding requires extension or refit.

</details>

## 7. Problems

1. How many distinct quadratic terms are needed in three dimensions?
2. Explain why a centered second difference annihilates any affine function and why noisy samples pose a problem.
3. Measure curvature on a ramp and a quadratic at two step sizes. Add the same error to the center each time.

<details>
<summary>Solution to problem 1</summary>

Three squares and three pair products give six terms. Along with the constant and three linear terms there are ten local columns.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/30_hessian_lle.ipynb) · [Diffusion Maps](29_diffusion_maps.md) · [MDS (Multidimensional Scaling)](31_mds.md)

For the geometry behind this estimator see [Donoho and Grimes on Hessian eigenmaps](https://pmc.ncbi.nlm.nih.gov/articles/PMC156245/).
