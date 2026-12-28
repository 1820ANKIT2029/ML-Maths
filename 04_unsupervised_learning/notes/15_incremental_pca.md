# 04.2.d · Incremental PCA

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/15_incremental_pca.ipynb)

## 1. Can yesterday's discarded direction become today's principal axis?

A sensor first varies mostly east to west. A second batch brings new variation north to south. Storing only the leading axis of the first batch can change the final answer.

Incremental PCA updates a low-rank representation a batch at a time.

```text
old singular rows -----+
centered new batch ----+--> stack --> thin SVD --> retain r
mean-shift row --------+
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $a,b$ | Old and new sample counts |
| $\mu_a,\mu_b$ | Batch means |
| $S_a,S_b$ | Unnormalized centered scatter matrices |
| $V,\Sigma$ | Retained right singular vectors and singular values |

$$
\mu=(a\mu_a+b\mu_b)/(a+b)\qquad\tag{1}
$$

The scatter $S$ is a sum of centered outer products. Divide by $a+b-1$ to get the combined sample covariance. The mean-correction matrix has rank at most one because it uses a single direction of change between batches.

$$
S=S_a+S_b+\frac{ab}{a+b}(\mu_a-\mu_b)(\mu_a-\mu_b)^\top\qquad\tag{2}
$$

For each batch expand deviations around its own mean. The cross terms vanish because centered rows sum to zero. The remaining mean shifts give the outer product above. Stack $\Sigma V^\top$, centered incoming rows and $\sqrt{ab/(a+b)}(\mu_a-\mu_b)^\top$. The first block contributes $V\Sigma^2V^\top$ to the Gram matrix. This equals $S_a$ before truncation and approximates it after compression. The other blocks contribute $S_b$ and the mean correction. By the PCA projection argument, keeping the top $r$ right singular vectors minimizes squared reconstruction error for this stack.

## 3. A counterexample to exact streaming truncation

Let the batches have the same mean and diagonal scatter matrices $S_a=\operatorname{diag}(5,4)$ and $S_b=\operatorname{diag}(0,2)$. Compare retaining both directions with compressing the first batch to rank one.

$$
S_a+S_b=\begin{bmatrix}5&0\\0&6\end{bmatrix},\qquad (S_a)_1+S_b=\begin{bmatrix}5&0\\0&2\end{bmatrix}.\qquad\tag{3}
$$

Here $(S_a)_1$ keeps only the largest eigenvalue and its direction. The exact and approximate leading axes are perpendicular. The mean correction is zero, so no improvement in mean tracking can recover the lost scatter.

## 4. A worked example

![Shift column multiplied by Shift row gives Correction.](../diagrams/15_incremental_pca.svg)

Find entry $(1,1)$ of **Correction**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}2\\1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&1\end{bmatrix}=\begin{bmatrix}4&2\\2&1\end{bmatrix}\qquad\tag{4}
$$

Two batches of two identical rows each have zero internal scatter. If their means differ by $(2,1)$ the multiplier is 1. The displayed matrix has trace 5. Omitting it would discard all variation.

## 5. Algorithm and assumptions

1. Keep old means and singular directions.
2. Stack a centered batch with a mean correction.
3. Refactor and retain leading directions.

**When to use it.** Tall matrices from streams or disk. Batches span a reasonably stable population.

**A point to watch.** Averaging within-batch covariances misses mean shifts.

## 6. Experimental design

**Preprocessing Required:** Keep the original units when magnitudes already mean the same thing. Estimate any centering or scaling from training rows.

**Evaluation design:** For each fold, learn the representation on training rows and freeze it on validation rows. Compare pairwise distance distortion for projection, absolute source correlation for ICA, log likelihood for factor analysis and reconstruction error otherwise.

**Sanity Check:** Compare reconstruction error under two batch sizes with the same order.

**Question for the experiment.** How close are the validation errors across batch sizes? Repeat after reversing the order of training rows.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Batch size | Rows per update | Poor approximation or invalid rank | Memory pressure |
| Rank | History retained | Lost directions | More storage |

**Strengths (Pros):**

- Bounded batch memory
- Streaming updates

**Weaknesses (Cons):**

- Order dependent
- Truncation irreversible

**Time & Space Complexity:** For batch size $b$ and retained rank $r$, a dense update with $b+r\ge d$ costs $O((b+r)d^2)$ time and $O((b+r)d)$ storage. Query in $O(dr)$.

</details>

## 7. Problems

1. When can you omit the batch mean correction?
2. Give a two-batch example in which early truncation rotates the leading axis by a right angle.
3. Recover both leading eigenvectors and compare them using an absolute inner product.

<details>
<summary>Solution to problem 1</summary>

When both means are identical, their difference and its outer product vanish.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/15_incremental_pca.ipynb) · [Sparse PCA](14_sparse_pca.md) · [Randomized PCA](16_randomized_pca.md)
