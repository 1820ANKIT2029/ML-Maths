# 10.1f · OPE and VERSE · Higher-order Proximity

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/06_proximity_verse.md) · [Lecture](../lectures/06_proximity_verse.md) · [Notebook](../notebooks/06_proximity_verse.ipynb)

**Syllabus coverage.** OPE, VERSE

## 1. How can a distant node be similar to a source even on a one-way graph?

The syllabus leaves OPE unexpanded. This lesson covers two relevant proximity methods, HOPE and AROPE, alongside VERSE. Imagine a chain of citations. A later paper may indirectly cite an earlier one while the reverse path is impossible.

![OPE and VERSE · Higher-order Proximity · A reaches C in two hops. The dashed arrow represents a derived similarity. C has no return path to A.](../diagrams/06_proximity_verse.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $A$ | directed adjacency |
| $S$ | chosen proximity matrix |
| $K,w_k$ | maximum path length and coefficient |
| $\beta$ | positive decay factor |
| $U,V$ | source and target factors with d columns |
| $P,Q$ | target and predicted row distributions |

$$
S_K=\sum_{k=1}^K w_kA^k,\quad S_{\rm Katz}=(I-\beta A)^{-1}-I,\qquad \min_{U,V}\|S-UV^\top\|_F^2\tag{1}
$$

Powers of A count walks for unweighted edges. AROPE combines finite orders. HOPE can factor an asymmetric proximity such as Katz, the infinite geometric sum with $\beta\rho(A)<1$ for spectral radius $\rho$. Separate source and target factors allow direction. Truncated singular value decomposition solves the unconstrained rank-at-most-$d$ approximation.

### Why truncating is optimal

Let $S=\sum_i s_i a_i b_i^\top$ with $s_1\ge s_2\ge\cdots\ge0$ and orthonormal singular vectors. For any candidate $X=UV^\top$, let $\Pi$ project orthogonally onto its column space. Orthogonal residuals give

$$
\|S-X\|_F^2=\|(I-\Pi)S\|_F^2+\|\Pi S-X\|_F^2
\ge \sum_i s_i^2(1-\|\Pi a_i\|^2).
$$

Each $\|\Pi a_i\|^2$ lies in $[0,1]$ and their sum is at most $\operatorname{rank}(\Pi)\le d$. Allocating this budget to the largest $s_i^2$ gives a lower bound $\sum_{i>d}s_i^2$ on the error. The first $d$ singular terms attain the bound, with factor columns $\sqrt{s_i}a_i$ and $\sqrt{s_i}b_i$.

### A shared table for VERSE

$$
Q=\operatorname{softmax}_{\rm row}(ZZ^\top),\quad L=\sum_i\mathrm{KL}(P_i\|Q_i),\qquad \nabla_ZL=[(Q-P)+(Q-P)^\top]Z\tag{2}
$$

VERSE starts with a specified similarity distribution P and learns a shared embedding table Z. The gradient shown is for complete normalized rows with equal weights. For logits $M=ZZ^\top$, the derivative of the row cross-entropy with respect to $M$ is $E=Q-P$. Varying $Z$ gives $dM=dZ\,Z^\top+Z\,dZ^\top$. In $\operatorname{tr}(E^\top dM)$ the two terms contribute $EZ$ and $E^\top Z$ to the gradient. Practical training samples examples and noise. A symmetric logit matrix constrains which directional preferences the model can fit.

## 3. A worked example

Multiply **Adjacency** by **Adjacency**. Predict the shape of **Length-two counts** and compute its top-left entry.

![Adjacency times Adjacency gives Length-two counts](../diagrams/matrix/06_proximity_verse.svg)

$$
\begin{bmatrix}0&1&0\\0&0&1\\0&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0&1&0\\0&0&1\\0&0&0\end{bmatrix}=\begin{bmatrix}0&0&1\\0&0&0\\0&0&0\end{bmatrix}\tag{3}
$$

The first entry is $(0)(0) + (1)(0) + (0)(0)=0$. Only the top-right entry is one. With decay one half, the A to C Katz similarity is one quarter. Every walk of length three or more vanishes here.

### Why does the Katz inverse subtract the identity?

Multiply the finite sum including the zero-order term by its geometric denominator. Adjacent terms cancel.

$$
(I-\beta A)\sum_{j=0}^K(\beta A)^j=I-(\beta A)^{K+1}\tag{4}
$$

When the final power decays the sum converges to the inverse. Removing I discards the zero-length walk. Positive-length cycles can still contribute to the diagonal.

## 4. Can a symmetric dot product exactly recover this directed Katz matrix?

No. A shared table produces equal logits for the two directions. Two tables can score the directions differently.

### Does a symmetric logit matrix imply symmetric row probabilities?

The denominators depend on the source. Symmetric logits can give different probabilities in opposite directions.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Decay factor | long-path influence | indirect links ignored | unstable infinite sum |

**Strength.** The similarity can reflect the downstream task.

**Assumptions and limitations.** A zero row requires an explicit fallback before normalization. Dense proximity can exhaust memory.

**Time and space.** A dense Katz solve costs $O(n^3)$ work and $O(n^2)$ space. A factor score costs $O(d)$.

## 6. Experiment

Calculate Katz by solving a system and by summing the surviving powers. Compare its directional entries with a shared-vector similarity.

<details>
<summary>Worked solution</summary>

The indirect score is 0.25. The reverse entry is zero.

</details>

## 7. Problem set

1. Can a symmetric dot product exactly recover this directed Katz matrix?
2. Does a symmetric logit matrix imply symmetric row probabilities?
3. Calculate Katz by solving a system and by summing the surviving powers. Compare its directional entries with a shared-vector similarity.

[Open the problem set](../notebooks/06_proximity_verse.ipynb) · [DeepWalk](../notes/01_deepwalk.md) · [LINE · Large-scale Information Network Embedding](../notes/03_line.md)

Further reading · [HOPE](https://www.kdd.org/kdd2016/papers/files/rfp0184-ouA.pdf) · [AROPE](https://www.kdd.org/kdd2018/accepted-papers/view/arbitrary-order-proximity-preserved-network-embedding) · [VERSE](https://arxiv.org/abs/1803.04742)
