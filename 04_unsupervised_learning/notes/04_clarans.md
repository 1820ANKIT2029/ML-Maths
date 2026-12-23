# 04.1.a.iv · CLARANS

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/04_clarans.ipynb)

## 1. What does a failed search tell us?

A planner tries swapping one existing depot with one unused location. A long succession of failures may mean that good swaps are rare or that the planner keeps trying the same swaps.

CLARANS looks for better medoids by sampling possible swaps.

```text
medoid {1}: cost 9 ---- swap 1 -> 2 ----> {2}: cost 7
         |
         +---- untried neighbor {3}
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $M$ | Set of $k$ medoid indices |
| $D$ | Pairwise distance matrix $n\times n$ |
| $S_M$ | Selector matrix $n\times k$ |
| $M'$ | Set after a proposed swap |

$$
a_i(M)=\min_j(DS_M)_{ij}\qquad\tag{1}
$$

Write $a(M)$ as a column of the $n$ nearest-medoid distances. Left multiplication by the transposed ones vector sums these costs. Because $\Delta$ is new cost minus old cost, an improvement has negative sign.

$$
J(M)=\mathbf1_n^\top a(M),\qquad \Delta=J(M')-J(M)\qquad\tag{2}
$$

Each feasible set has $k(n-k)$ single-swap neighbors. Sample one. When $\Delta<0$, replace $M$ and reset the failed-proposal counter. A failed search only describes the sampled moves. Save the lowest cost across independent starts. Under uniform draws with replacement, missing all improving moves in $s$ trials has probability $(1-p)^s$ for improving fraction $p$.

## 3. The cost of revisiting a neighbor

Fix the current set of medoids. Among $M$ possible swaps suppose $g$ improve the objective. For $b$ uniform draws with replacement the miss probability is $(1-g/M)^b$. When draws are distinct, count the samples consisting entirely of failures.

$$
P(\text{miss})=\frac{\binom{M-g}{b}}{\binom M b}=\prod_{j=0}^{b-1}\left(1-\frac{g}{M-j}\right),\qquad b\le M-g.\qquad\tag{3}
$$

Every factor is at most the first. Taking more than $M-g$ distinct swaps guarantees success if $g>0$. Accepting a move changes the neighborhood and restarts this reasoning.

## 4. A worked example

![Distance D multiplied by Old then new gives Swap distances.](../diagrams/04_clarans.svg)

Find entry $(3,1)$ of **Swap distances**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}0&2&7\\2&0&5\\7&5&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\0&0\end{bmatrix}=\begin{bmatrix}0&2\\2&0\\7&5\end{bmatrix}\qquad\tag{4}
$$

Moving the single medoid from 1 to 2 changes total distance from 9 to 7. The change is $-2$, so accept the swap.

## 5. Algorithm and assumptions

1. Start from a random medoid set.
2. Evaluate a random one-for-one swap.
3. Accept improvements and restart after repeated failures.

**When to use it.** Moderate dissimilarity datasets with expensive swap searches. Useful solutions are reachable by local moves.

**A point to watch.** Reaching the failure budget does not prove local optimality.

## 6. Experimental design

**Preprocessing Required:** Choose comparable units before computing distances. Impute missing features before building neighborhoods.

**Evaluation design:** Fit each partition on the observed sample. Compare labels on shared rows of two independent subsamples using adjusted Rand index. Check coverage before interpreting agreement. No labels are used for fitting.

**Sanity Check:** Plot best cost against proposals for several seeds.

**Question for the experiment.** When you increase the failure budget, does the stability gain justify the extra swap evaluations?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Failed trials | Neighborhood budget | Misses useful swaps | Slow search |
| Starts | Coverage | Seed sensitivity | Extra cost |

**Strengths (Pros):**

- Limits swap work
- Uses real points

**Weaknesses (Cons):**

- Random quality
- Can miss improvements

**Time & Space Complexity:** With cached distances and $s$ total proposals, naive rescoring costs $O(snk)$ plus $O(n^2d)$ setup. Store $O(n^2+nk)$. Query in $O(kd)$.

</details>

## 7. Problems

1. If one in ten moves improves the cost, how likely are ten independent failures?
2. Compare the chance of missing all improving swaps under two sampling schemes at a fixed state.
3. For 10 swaps, 2 improvements and 4 attempts, count the distinct samples and compare with independent draws.

<details>
<summary>Solution to problem 1</summary>

The probability is $0.9^{10}\approx0.349$. Ten failures are fairly plausible even with improving moves available.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/04_clarans.ipynb) · [K-Medians](03_k_medians.md) · [Mini-batch K-Means](05_mini_batch_k_means.md)
