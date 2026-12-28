# 06.7c · GraphSAGE

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/48_graphsage.md) · [Full lecture](../lectures/48_graphsage.md) · [Problem set](../notebooks/48_graphsage.ipynb)

### 1. The Big Picture (What & Why)

**How can a model embed a node absent during training?**

A new user has a profile and links but no learned entry in an embedding table.

GraphSAGE learns shared neighborhood aggregation rules and can apply them inductively to new nodes.

### 2. How It Works (Intuition & Algorithm)

Sample a bounded number of neighbors, estimate their average features and combine the result with a separate copy of the node's own features.

~~~text
sample neighbors
   |
   +--> aggregate features
   |
   +--> join self and mean
   |
   +--> project
~~~

### 3. Visual / Diagram

![sample neighbors → aggregate features → join self and mean → project](../diagrams/48_graphsage.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $H$ | n by d features |
| $P$ | row-normalized neighborhood map |
| $W$ | 2d by h weights |
| $S_i$ | sampled neighbors |
| $k,\hat m_i$ | number of draws and estimated mean |
| $\sigma$ | activation |

$$
H'=\sigma([H,PH]W)\tag{1}
$$

In mean aggregation replace a full row average by a sample average. Under uniform sampling with replacement, each draw has the full mean as expectation. Concatenate the node's own vector to preserve its separate role.

$$
\hat m_i=\frac1k\sum_{j\in S_i}h_j,\qquad \operatorname{Cov}(\hat m_i)=\Sigma_i/k\tag{2}
$$

Here $k\ge1$ and $S_i$ lists draws with multiplicity from a nonempty neighborhood. The matrix $\Sigma_i$ is covariance of a uniformly drawn neighbor. Writing $X_a$ for draw $a$, the covariance is $k^{-2}\sum_{a,b}\operatorname{Cov}(X_a,X_b)$. Independence kills all off-diagonal terms, leaving $k\Sigma_i/k^2$. A nonlinear transformation of this estimate need not be unbiased.

**Key assumptions.** The covariance expression uses uniform independent sampling with replacement. Without replacement the variance has a finite-population correction.

#### Worked example

Find entry $(1,1)$ of **Means** by pairing the first row of **Sample selector** with the first column of **Neighbors**. Predict the output shape first.

![Sample selector times Neighbors gives Means.](../diagrams/matrix/48_graphsage.svg)

$$
\begin{bmatrix}1/2&0&1/2\\0&1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\\8\end{bmatrix}=\begin{bmatrix}5\\6\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (0)(4) + (1/2)(8)=5$. Two sampled neighborhoods give 5 and 6. Even at the same node different samples produce different embeddings.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Fanout | samples per node | noisy means | large sample trees |

**Strength.** Works on new nodes with usable features.

**Limitation.** Sampling introduces variance.

**Time and space.** A single root can require $O(k^L)$ sampled positions for $k>1$, with feature memory proportional to positions times width.

### 6. Practical Checks & Companion Notebook

**Experiment.** Sample neighbors with replacement and compare observed mean variance against the exact formula.

**Sanity check.** Compute the population variance using the full finite list. Sampling without replacement would reduce the variance further.

[Open the problem set](../notebooks/48_graphsage.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** How fast can the sample tree grow?

<details>
<summary>Worked argument</summary>

With $k$ new neighbors per parent and depth $L$, the sampled positions number $1+k+\cdots+k^L$ before deduplication. Shared neighbors reduce distinct node count but do not remove the worst case.

</details>

**Related topics.** [GCN](../notes/46_gcn.md) · [MPNN](../notes/49_mpnn.md)
