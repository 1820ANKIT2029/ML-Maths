# 04.3.g · Diffusion Maps

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/29_diffusion_maps.ipynb)

## 1. When do two starting locations become indistinguishable?

A commuter switches between two districts with probability one tenth per step. After many steps the distribution of destinations barely reveals where the commuter began.

Diffusion maps represent how similarly random walks spread from different points.

```text
start [1,-1] -> one step [.5,-.5] -> two [.25,-.25]
       signed contrast decays while total mass is preserved
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $W$ | Symmetric affinity matrix |
| $D$ | Diagonal row sums |
| $P$ | Random walk matrix $D^{-1}W$ |
| $\pi$ | Stationary probabilities proportional to degree |
| $\lambda_j,\psi_j$ | Eigenpairs of $P$ normalized under $\pi$ |

$$
Y_{ij}=\lambda_j^t\psi_j(i)\qquad\tag{1}
$$

Each row of $P^t$ is the probability distribution after $t$ steps from one starting point. Dividing squared differences by the stationary mass $\pi_a$ reduces the influence of destinations that are common from almost everywhere.

$$
D_t^2(i,l)=\sum_a(P^t_{ia}-P^t_{la})^2/\pi_a\qquad\tag{2}
$$

Let $W$ be symmetric and nonnegative with positive degrees, $s=\operatorname{tr}D$, and $\Pi=D/s=\operatorname{diag}(\pi)$. Detailed balance holds since $\Pi P=W/s$ is symmetric. Diagonalize $\Pi^{1/2}P\Pi^{-1/2}=U\Lambda U^\top$ with orthogonal $U$. The right eigenvectors $\Psi=\Pi^{-1/2}U=\sqrt{s}\,D^{-1/2}U$ satisfy $\Psi^\top\Pi\Psi=I$.

For integer $t\ge0$, $P^t=\Psi\Lambda^t\Psi^\top\Pi$. Thus $P^t_{ia}/\pi_a=\sum_j\lambda_j^t\psi_j(i)\psi_j(a)$. Subtract the analogous row for $l$, square and sum with weights $\pi_a$. Orthogonality removes the cross terms, giving

$$
D_t^2(i,l)=\sum_j\lambda_j^{2t}(\psi_j(i)-\psi_j(l))^2.
$$

The constant mode cancels. Retain the largest nontrivial magnitudes for a truncated map. A mode with eigenvalue $-1$ survives even at long times.

## 3. A two-state diffusion distance

Let $P$ have diagonal entries 0.9 and off-diagonal entries 0.1. The stationary probabilities are both $1/2$. The row difference $(1,-1)$ is a left eigenvector of $P$ with eigenvalue 0.8. After $t$ steps the difference of the destination distributions is $0.8^t(1,-1)$. Thus

$$
D_t^2(1,2)=\frac{0.8^{2t}}{1/2}+\frac{0.8^{2t}}{1/2}=4(0.8)^{2t}.\qquad\tag{3}
$$

A longer walk suppresses differences at a rate determined by the nonconstant eigenvalue.

## 4. A worked example

![Transition P multiplied by Contrast gives After one step.](../diagrams/29_diffusion_maps.svg)

Find entry $(1,1)$ of **After one step**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}3/4&1/4\\1/4&3/4\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}1/2\\-1/2\end{bmatrix}\qquad\tag{4}
$$

The signed contrast shrinks by $1/2$. After three steps only $1/8$ of its original magnitude survives. The constant vector remains unchanged because rows sum to one.

## 5. Algorithm and assumptions

1. Create positive local affinities.
2. Normalize rows into transition probabilities.
3. Scale nonconstant modes by diffusion time.

**When to use it.** Connected graphs and slowly changing latent states. A reversible connected walk represents useful similarity.

**A point to watch.** Using eigenvectors without eigenvalue powers removes diffusion-time weighting.

## 6. Experimental design

**Preprocessing Required:** Choose units before computing distances. Check for duplicates and disconnected neighborhoods.

**Evaluation design:** These are joint embeddings $Y=F(X)$. Refit on the same rows at different settings and compare local rank preservation with trustworthiness. These are in-sample diagnostics, not a forecast for unseen rows.

**Sanity Check:** Compare local preservation at times 1 and 5.

**Question for the experiment.** Which structures fade first as diffusion time rises? Compare the plots with the trustworthiness scores.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Time | Smoothing | Noisy details | Modes vanish |
| Bandwidth | Connectivity | Isolated nodes | Uniform walk |

**Strengths (Pros):**

- Multiscale analysis
- Interpretable decay

**Weaknesses (Cons):**

- Bandwidth sensitive
- Dense spectral cost

**Time & Space Complexity:** Dense affinities cost $O(n^2d)$ time and $O(n^2)$ space. Dense eigenanalysis costs $O(n^3)$. Extending $r$ modes with all neighbors takes $O(nd+nr)$.

</details>

## 7. Problems

1. What happens to a mode with eigenvalue 0.2 after four steps?
2. Derive the exact diffusion distance after an arbitrary number of steps.
3. Compute the destination distributions by matrix powers. Verify the formula at times 0, 1 and 10.

<details>
<summary>Solution to problem 1</summary>

The coordinate multiplier is $0.2^4=0.0016$. Fast-decaying modes contribute little at long times.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/29_diffusion_maps.ipynb) · [LTSA (Local Tangent Space Alignment)](28_ltsa.md) · [Hessian LLE](30_hessian_lle.md)
