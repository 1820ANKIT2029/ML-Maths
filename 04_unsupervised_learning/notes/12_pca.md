# 04.2.a · Principal Component Analysis (PCA)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/12_pca.ipynb) · [Next lecture in the core sequence](19_ica.md)

## 1. Which line loses the least information?

Imagine a sensor recording two readings at every tick, but a transmitter that can send only one number. We may send any linear combination of the readings and agree in advance how to reconstruct both at the receiver. Which direction should we keep? We will first solve the one-number problem and then allow several coordinates.

PCA learns perpendicular directions that retain the most variation.

```text
feature 2 ^         * (1,1)
          |       /
          |     *   principal axis
          |   /
          | * (-1,-1)
          +----------------> feature 1
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $A$ | Centered data $X-\mathbf1\mu^\top$ |
| $S$ | Sample covariance $A^\top A/(n-1)$ |
| $V$ | Matrix of $r$ orthonormal axes, $d\times r$ |
| $Z$ | Scores $n\times r$ |

$$
Z=AV,\qquad \hat X=ZV^\top+\mathbf1\mu^\top\qquad\tag{1}
$$

A column $v$ of $V$ is a direction in feature space. A column $Av$ of $Z$ contains the signed distance along that axis from the training mean $\mu$. Multiplication by $V^\top$ then maps all retained coordinates back into feature space.

$$
\min_{V^\top V=I_r}\|A-AVV^\top\|_F^2\qquad\tag{2}
$$

Expanding the squared norm and using $V^\top V=I_r$ gives $\|A\|_F^2-(n-1)\operatorname{tr}(V^\top SV)$. Maximizing captured variance is therefore equivalent to minimizing reconstruction error. For one unit vector $v$, stationarity of $v^\top Sv-\lambda(v^\top v-1)$ gives $Sv=\lambda v$. Select the $r$ largest eigenvalues.

## 3. Two ways to choose a principal axis

Take a centered measurement $a=x-\mu$. Choose a direction $v$ with $v^\top v=1$. If the sender transmits $t$, the receiver reconstructs $tv$. Fix the direction and minimize over the message itself.

$$
\|a-tv\|^2=a^\top a-2t v^\top a+t^2=(t-v^\top a)^2+\|a\|^2-(v^\top a)^2.\qquad\tag{3}
$$

The best message is $t=v^\top a$. At this value the error is the squared length of $a$ minus the squared length retained along $v$. Adding over the sample gives

$$
\sum_i\|a_i-vv^\top a_i\|^2=\|A\|_F^2-v^\top A^\top A v=\|A\|_F^2-(n-1)v^\top Sv.\qquad\tag{4}
$$

The first term is independent of the axis. The second asks us to maximize a variance. The unit-length constraint matters because scaling an axis of positive variance by a large constant makes the variance arbitrarily large.

Why is the principal eigenvector the maximum rather than merely a stationary point? Write $v=\sum_j b_j u_j$ in an orthonormal eigenbasis of $S$, with decreasing eigenvalues. Because $\sum_j b_j^2=1$,

$$
v^\top Sv=\sum_j b_j^2\lambda_j\le\lambda_1\sum_j b_j^2=\lambda_1.\qquad\tag{5}
$$

Equality requires all weight to lie in the top eigenspace. For $r$ orthonormal axes, put $p_j=\|V^\top u_j\|^2$. Orthogonal projection cannot increase length, so $0\le p_j\le1$. By completeness of the eigenbasis, $\sum_jp_j=\operatorname{tr}(V^\top V)=r$. Thus the missing mass $\sum_{j\le r}(1-p_j)$ equals $\sum_{j>r}p_j$. Moving this mass from the lower eigenvalues to the first $r$ cannot decrease $\sum_j\lambda_jp_j=\operatorname{tr}(V^\top SV)$. Taking $V=(u_1,\ldots,u_r)$ attains the upper bound $\sum_{j=1}^r\lambda_j$. Consequently the minimum reconstruction error is $(n-1)\sum_{j>r}\lambda_j$.

The result describes geometry in the chosen units. Measuring one sensor in millivolts and the other in volts changes the covariance even if the physical signals are unchanged. Standardizing both columns answers a different, sometimes preferable, question.

## 4. A worked example

![Centered transpose multiplied by Centered data gives Scatter.](../diagrams/12_pca.svg)

Find entry $(1,1)$ of **Scatter**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}-1&0&1\\-1&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1&-1\\0&0\\1&1\end{bmatrix}=\begin{bmatrix}2&2\\2&2\end{bmatrix}\qquad\tag{6}
$$

Divide by 2 for sample covariance. Every entry is 1. The unit vector $(1,1)^\top/\sqrt2$ has eigenvalue 2 and the perpendicular axis has eigenvalue 0. One component reconstructs all three rows exactly.

## 5. Algorithm and assumptions

1. Subtract the training mean.
2. Find leading covariance eigenvectors.
3. Project rows and reconstruct from scores.

**When to use it.** Compression and visualization of continuous measurements. High variance contains useful information.

**A point to watch.** Axis signs can flip without changing the projection.

## 6. Experimental design

**Preprocessing Required:** Keep the original units when magnitudes already mean the same thing. Estimate any centering or scaling from training rows.

**Evaluation design:** For each fold, learn the representation on training rows and freeze it on validation rows. Compare pairwise distance distortion for projection, absolute source correlation for ICA, log likelihood for factor analysis and reconstruction error otherwise.

**Sanity Check:** Plot held-out squared reconstruction error against rank.

**Question for the experiment.** For each candidate rank, explain why variance retained on a training fold need not equal variance retained on its validation rows. Check which means and scales were learned on the training rows.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Components | Rank | Loses structure | Retains noise |
| Whitening floor | Small variances | Amplifies noise | Suppresses weak axes |

**Strengths (Pros):**

- Optimal linear squared fit
- Orthogonal scores

**Weaknesses (Cons):**

- Unit sensitive
- Misses curved structure

**Time & Space Complexity:** For $n\ge d$, covariance fitting costs $O(nd^2+d^3)$ time and $O(d^2)$ extra space. Projection takes $O(dr)$.

</details>

## 7. Problems

1. Why do the scores of two different principal axes have zero sample covariance?
2. Prove that the best scalar message is a projection. Extend the loss identity to two perpendicular directions. What fails to be unique if the leading eigenvalues are equal?
3. Compute the rank-one reconstruction two ways. Compare an eigenvector solution against a dense sweep of angles and verify that the discarded eigenvalue predicts the residual energy.

<details>
<summary>Solution to problem 1</summary>

Their covariance is $v_i^\top S v_j=\lambda_jv_i^\top v_j=0$ by orthogonality.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/12_pca.ipynb) · [Independent Component Analysis (ICA)](19_ica.md) · [Singular Value Decomposition (SVD / Truncated SVD)](21_svd.md)

Further reading · [Stanford CS229 — Principal Component Analysis (PCA)](https://cs229.stanford.edu/notes2020spring/cs229-notes10.pdf)
