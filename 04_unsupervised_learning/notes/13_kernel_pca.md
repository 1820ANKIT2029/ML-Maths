# 04.2.b · Kernel PCA

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/13_kernel_pca.ipynb)

## 1. How do we project a single new observation?

A similarity engine returns a vector of comparisons with the training set. Centering a batch containing just this new observation would turn its feature vector into zero.

Kernel PCA finds high-variance directions after an implicit nonlinear feature transformation.

```text
x1,x2 -> kernel K -> center H K H -> eigenvector u
                                    |
                              score sqrt(lambda) u
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $K$ | Gram matrix $K_{ij}=k(x_i,x_j)$ |
| $H$ | Centering operator $I_n-\mathbf1\mathbf1^\top/n$ |
| $U,\Lambda$ | Eigenvectors and positive eigenvalues of $K_c$ |
| $Z$ | Coordinates $n\times r$ |

$$
K_c=HKH,\qquad Z=U_r\Lambda_r^{1/2}\qquad\tag{1}
$$

The entry $k(x_i,x_j)$ is an inner product in a transformed feature space. Centering by $H$ subtracts row and column averages and restores the grand average. Each diagonal element of $\Lambda_r^{1/2}$ is a square root, so $ZZ^\top$ reproduces the retained part of $K_c$.

$$
\max_{U_r^\top U_r=I_r}\operatorname{tr}(U_r^\top K_c U_r)\qquad\tag{2}
$$

If $\Phi$ contains feature rows, centered features are $H\Phi$. Their Gram matrix is $H\Phi\Phi^\top H$. The trace maximization follows the same projection argument as PCA, now applied to $K_c$. For a unit eigenvector $u_j$ with $\lambda_j>0$, the squared norm of $\Phi^\top Hu_j$ is $u_j^\top K_c u_j=\lambda_j$. Thus $v_j=\Phi^\top Hu_j/\sqrt{\lambda_j}$ is a unit feature axis, and $H\Phi v_j=K_c u_j/\sqrt{\lambda_j}=\sqrt{\lambda_j}u_j$. Discard zero eigenvalues before dividing. For new rows center their similarities using training averages and multiply by $U_r\Lambda_r^{-1/2}$. A learned inverse is approximate.

## 3. Centering without seeing the feature map

Write $\phi_i$ for training features, $\bar\phi$ for their mean and $k_i=\phi_i^\top\phi(x)$ for the similarities of a new point $x$. Expand both factors around the same training mean.

$$
(\phi_i-\bar\phi)^\top(\phi(x)-\bar\phi)=k_i-\frac1n\sum_j K_{ij}-\frac1n\sum_j k_j+\frac1{n^2}\sum_{j,l}K_{jl}.\qquad\tag{3}
$$

The last term restores the mean inner product subtracted twice. The resulting vector sums to zero across training rows. Thus a prediction depends on the training set and the individual query alone.

## 4. A worked example

![Centering H multiplied by Gram K gives Centered product.](../diagrams/13_kernel_pca.svg)

Find entry $(1,1)$ of **Centered product**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1/2&-1/2\\-1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&2\end{bmatrix}=\begin{bmatrix}1&-1\\-1&1\end{bmatrix}\qquad\tag{4}
$$

Here the output already has zero row sums, so right multiplication by $H$ leaves it unchanged. Its eigenvalues are 2 and 0, giving one score column $(1,-1)^\top$ up to sign.

## 5. Algorithm and assumptions

1. Build kernel similarities.
2. Center both axes of the Gram matrix.
3. Scale its leading eigenvectors into coordinates.

**When to use it.** Small nonlinear datasets with a meaningful kernel. A positive semidefinite kernel expresses useful similarity.

**A point to watch.** Centering raw inputs does not center a nonlinear Gram matrix.

## 6. Experimental design

**Preprocessing Required:** Keep the original units when magnitudes already mean the same thing. Estimate any centering or scaling from training rows.

**Evaluation design:** For each fold, learn the representation on training rows and freeze it on validation rows. Compare pairwise distance distortion for projection, absolute source correlation for ICA, log likelihood for factor analysis and reconstruction error otherwise.

**Sanity Check:** Check validation reconstruction across kernel widths with the inverse penalty fixed.

**Question for the experiment.** Which kernel width gives the lowest validation reconstruction error? How might the learned inverse affect that ranking?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| gamma | RBF locality | Nearly flat kernel | Isolated points |
| Rank | Axes | Lossy | Small eigenvalue instability |

**Strengths (Pros):**

- Nonlinear scores
- Implicit features

**Weaknesses (Cons):**

- Large Gram matrix
- Approximate inverse

**Time & Space Complexity:** Dense training uses $O(n^2d+n^3)$ time and $O(n^2)$ space. Query cost is $O(nd+nr)$.

</details>

## 7. Problems

1. What does centering do to a kernel whose entries are all the same?
2. Derive the centered cross-kernel for one query and show why its entries sum to zero.
3. Use a linear kernel on three rows. Compare the centered similarities with inner products of explicitly centered features.

<details>
<summary>Solution to problem 1</summary>

The kernel is a multiple of $\mathbf1\mathbf1^\top$. Since $H\mathbf1=0$, the centered matrix vanishes.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/13_kernel_pca.ipynb) · [Principal Component Analysis (PCA)](12_pca.md) · [Sparse PCA](14_sparse_pca.md)
