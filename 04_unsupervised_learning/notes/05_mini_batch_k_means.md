# 04.1.a.v · Mini-batch K-Means

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/05_mini_batch_k_means.ipynb)

## 1. How much influence should the next batch have?

Two sensors upload batches of different sizes. Giving each upload half the weight would make the less active sensor unusually influential.

Mini-batch K-means updates centers from small samples of the data.

```text
old center 4 x 3 -> sum 12 --+
incoming 6 and 7 -> sum 13 --+-> total 25 / 5 -> center 5
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $B$ | Batch matrix $b\times d$ |
| $Z$ | Batch assignments $b\times k$ |
| $m_j,r_j$ | Previous and incoming counts for center $j$ |
| $C$ | Center matrix $k\times d$ |

$$
c_j'=\frac{m_j c_j+\sum_{i:z_i=j}B_{i:}^\top}{m_j+r_j}\qquad\tag{1}
$$

Use the ratio when $m_j+r_j>0$ and keep the center unchanged if both counts are zero. The assignment $z_i$ refers to the current batch. In the numerator, $m_jc_j$ reconstructs the vector sum of points already credited to center $j$. The method keeps these past assignments fixed even if centers subsequently move.

$$
J(C)=\sum_i\min_j\|x_i-c_j\|^2\qquad\tag{2}
$$

For one incoming point, subtract the old center from the new one to obtain $(x-c_j)/(m_j+1)$. For a batch, $Z^\top B$ collects sums and $Z^\top\mathbf1_b$ gives counts. With old count vector $m$ and new counts $r$, solve $\operatorname{diag}(m+r)C'=\operatorname{diag}(m)C+Z^\top B$, preserving untouched centers. This approximates the full objective and individual batches can raise it.

## 3. Remembering the correct sample size

For a single fixed cluster let $a$ be the mean of $m$ earlier observations and $b$ the mean of $s$ new assignments. The sum of all observations is $ma+sb$. Dividing through gives

$$
a_{\rm new}=a+\frac{s}{m+s}(b-a).\qquad\tag{3}
$$

For fixed incoming count $s>0$ the learning rate falls as $m$ grows. With $t$ batches of this size the original mean retains weight $m/(m+ts)$. With a fixed rate $0<\eta<1$, every update multiplies the old weight by $1-\eta$. The initial center retains weight $(1-\eta)^t$, which decays faster eventually because the ratio of successive weights is constant below one while $(m+ts)/(m+(t+1)s)$ tends to one. That alternative forgets early assignments, which can help under drift. Neither rule corrects an earlier assignment to the wrong center.

## 4. A worked example

![Old and new weights multiplied by Center and batch gives Running sum.](../diagrams/05_mini_batch_k_means.svg)

Find entry $(1,1)$ of **Running sum**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}3&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\6\\7\end{bmatrix}=\begin{bmatrix}25\end{bmatrix}\qquad\tag{4}
$$

A center at 4 summarizes three points. Two more values 6 and 7 give total 25 and count 5, hence the new center is 5. Averaging just the three displayed numbers would ignore past support.

## 5. Algorithm and assumptions

1. Sample a batch of b rows.
2. Assign against the current centers.
3. Add group sums and counts to the running means.

**When to use it.** Large numeric streams and memory-limited clustering. Batches sample the population fairly.

**A point to watch.** A running mean responds slowly after many observations if the distribution shifts.

## 6. Experimental design

**Preprocessing Required:** Choose comparable units before computing distances. Impute missing features before building neighborhoods.

**Evaluation design:** Fit each partition on the observed sample. Compare labels on shared rows of two independent subsamples using adjusted Rand index. Check coverage before interpreting agreement. No labels are used for fitting.

**Sanity Check:** Track full reference-set inertia over successive batches.

**Question for the experiment.** How does batch size affect the stability of the final groups when the sample changes?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Batch size | Rows per update | Noisy centers | Loses speed benefit |
| Passes | Refinement | Unsettled fit | Extra work |

**Strengths (Pros):**

- Streaming updates
- Small working set

**Weaknesses (Cons):**

- Order dependence
- Can neglect rare groups

**Time & Space Complexity:** $T$ batches cost $O(Tbkd)$ time with $O(bd+bk+kd)$ workspace. Query in $O(kd)$.

</details>

## 7. Problems

1. A sixth observation of 11 joins the example's cluster. What is its new center?
2. Derive the effective batch learning rate and explain when a fixed rate forgets faster.
3. Merge unequal batches in both orders. Compare the pooled mean with the unweighted average of the two batch means.

<details>
<summary>Solution to problem 1</summary>

The previous total was 25. Add 11 and divide by 6 to obtain 6.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/05_mini_batch_k_means.ipynb) · [CLARANS](04_clarans.md) · [Hierarchical Clustering (Agglomerative, Divisive)](06_hierarchical_clustering.md)
