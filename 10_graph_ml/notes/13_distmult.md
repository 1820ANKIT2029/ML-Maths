# 10.3d · DistMult

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/13_distmult.md) · [Lecture](../lectures/13_distmult.md) · [Notebook](../notebooks/13_distmult.ipynb)

### 1. The Big Picture (What & Why)

**How far can we get with one weight per latent coordinate?**

DistMult scores a triple by multiplying the matching coordinates of the head, relation and tail. It works like a feature agreement score whose priorities change with the relation. It is a useful baseline for symmetric links.

### 2. How It Works (Intuition & Algorithm)

~~~text
Select a relation weight vector
      |
      v
Multiply aligned entity features
      |
      v
Sum contributions and rank candidate entities
~~~

### 3. Visual / Diagram

![DistMult · A diagonal bilinear map assigns the same score in each direction, even when the training examples say otherwise.](../diagrams/13_distmult.svg)

A diagonal bilinear map assigns the same score in each direction, even when the training examples say otherwise.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $E$ | n by d entity table |
| $h,t$ | columns for two entities |
| $r$ | d relation weights |
| $D_r$ | diagonal matrix of r |
| $S_r$ | n by n score matrix |
| $y$ | binary label |

$$
s(h,r,t)=h^\top D_rt=\sum_j h_jr_jt_j,\qquad S_r=ED_rE^\top\tag{1}
$$

Because a real diagonal matrix equals its transpose, $S_r^\top=S_r$. A single query needs only $E(h\odot r)$, avoiding the full score matrix. Interpret the sigmoid of s as a training probability with the specified sampling scheme.

$$
L=\log(1+e^s)-ys+\tfrac\lambda2\|r\|^2,\qquad \nabla_rL=(\sigma(s)-y)(h\odot t)+\lambda r\tag{2}
$$

The derivative of softplus is sigmoid. Subtract a learning rate times the gradient. Similar derivatives update both entity vectors. The displayed $\lambda$ penalizes relation size. One can regularize entities too.

#### Worked example

Multiply **Entity rows** by **Weighted query**. Predict the shape of **Tail scores** and compute its top-left entry.

![Entity rows times Weighted query gives Tail scores](../diagrams/matrix/13_distmult.svg)

$$
\begin{bmatrix}1&2\\2&1\\0&3\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}0\\3\\-3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (2)(-1)=0$. For a separate query head (1,1) and relation (2,-1), the scores are zero, three and minus three. Positive first-coordinate agreement helps while the second coordinate is penalized.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| L2 penalty | parameter magnitude | scores grow excessively | signal shrinks |

**Strength.** A single matrix-vector product scores every tail.

**Assumptions and limitations.** Direction is lost and raw scores depend on the negative sampler.

**Time and space.** A triple costs $O(d)$ and ranking n candidates costs $O(nd)$ work before sorting. Entity storage is $O(nd)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compute a full score matrix and verify the query result. Compare the two directions under a general bilinear relation.

**Sanity check.** DistMult must remain symmetric. An off-diagonal term can break that equality.

[Open the problem set](../notebooks/13_distmult.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can a second inverse relation fix the symmetry of the first?**

<details>
<summary>Worked solution</summary>

No. The model can fit a different symmetric matrix for the inverse label. Each individual relation remains symmetric.

</details>

**Related topics.** [ComplEx](../notes/12_complex.md) · [Relational Graph Convolutional Networks](../notes/14_rgcn.md)

Further reading · [DistMult](https://arxiv.org/abs/1412.6575)
