# 10.1f · OPE and VERSE · Higher-order Proximity

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/06_proximity_verse.md) · [Lecture](../lectures/06_proximity_verse.md) · [Notebook](../notebooks/06_proximity_verse.ipynb)

### 1. The Big Picture (What & Why)

**How can a distant node be similar to a source even on a one-way graph?**

The syllabus leaves OPE unexpanded. This lesson covers two relevant proximity methods, HOPE and AROPE, alongside VERSE. Imagine a chain of citations. A later paper may indirectly cite an earlier one while the reverse path is impossible.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose a path-based similarity
      |
      v
Factor its matrix or normalize rows into distributions
      |
      v
Fit vectors and check directional retrieval
~~~

### 3. Visual / Diagram

![OPE and VERSE · Higher-order Proximity · A reaches C in two hops. The dashed arrow represents a derived similarity. C has no return path to A.](../diagrams/06_proximity_verse.svg)

A reaches C in two hops. The dashed arrow represents a derived similarity. C has no return path to A.

### 4. The Math (Normal Form & Core Equations)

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

Powers of A count walks for unweighted edges. AROPE combines finite orders. HOPE can factor an asymmetric proximity such as Katz, the infinite geometric sum with $\beta\rho(A)<1$ for spectral radius $\rho$. Separate source and target factors allow direction. Truncated singular value decomposition solves the unconstrained rank-d approximation.

$$
Q=\operatorname{softmax}_{\rm row}(ZZ^\top),\quad L=\sum_i\mathrm{KL}(P_i\|Q_i),\qquad \nabla_ZL=[(Q-P)+(Q-P)^\top]Z\tag{2}
$$

VERSE starts with a specified similarity distribution P and learns a shared embedding table Z. The gradient shown is for complete normalized rows with equal weights. For logits $M=ZZ^\top$, the derivative of the row cross-entropy with respect to $M$ is $E=Q-P$. Varying $Z$ gives $dM=dZ\,Z^\top+Z\,dZ^\top$. In $\operatorname{tr}(E^\top dM)$ the two terms contribute $EZ$ and $E^\top Z$ to the gradient. Practical training samples examples and noise. A symmetric logit matrix constrains which directional preferences the model can fit.

#### Worked example

Multiply **Adjacency** by **Adjacency**. Predict the shape of **Length-two counts** and compute its top-left entry.

![Adjacency times Adjacency gives Length-two counts](../diagrams/matrix/06_proximity_verse.svg)

$$
\begin{bmatrix}0&1&0\\0&0&1\\0&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0&1&0\\0&0&1\\0&0&0\end{bmatrix}=\begin{bmatrix}0&0&1\\0&0&0\\0&0&0\end{bmatrix}\tag{3}
$$

The first entry is $(0)(0) + (1)(0) + (0)(0)=0$. Only the top-right entry is one. With decay one half, the A to C Katz similarity is one quarter. Every walk of length three or more vanishes here.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Decay factor | long-path influence | indirect links ignored | unstable infinite sum |

**Strength.** The similarity can reflect the downstream task.

**Assumptions and limitations.** A zero row requires an explicit fallback before normalization. Dense proximity can exhaust memory.

**Time and space.** A dense Katz solve costs $O(n^3)$ work and $O(n^2)$ space. A factor score costs $O(d)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Calculate Katz by solving a system and by summing the surviving powers. Compare its directional entries with a shared-vector similarity.

**Sanity check.** The indirect score is 0.25. The reverse entry is zero.

[Open the problem set](../notebooks/06_proximity_verse.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can a symmetric dot product exactly recover this directed Katz matrix?**

<details>
<summary>Worked solution</summary>

No. A shared table produces equal logits for the two directions. Two tables can score the directions differently.

</details>

**Related topics.** [DeepWalk](../notes/01_deepwalk.md) · [LINE · Large-scale Information Network Embedding](../notes/03_line.md)

Further reading · [HOPE](https://www.kdd.org/kdd2016/papers/files/rfp0184-ouA.pdf) · [AROPE](https://www.kdd.org/kdd2018/accepted-papers/view/arbitrary-order-proximity-preserved-network-embedding) · [VERSE](https://arxiv.org/abs/1803.04742)
