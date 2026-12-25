# 10.3c · ComplEx

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/12_complex.md) · [Lecture](../lectures/12_complex.md) · [Notebook](../notebooks/12_complex.ipynb)

### 1. The Big Picture (What & Why)

**How can a diagonal model distinguish a triple from its reverse?**

ComplEx stores real and imaginary parts for each entity and relation. Conjugating the tail creates a term that changes sign under reversal. This supports directed relations such as parent of.

### 2. How It Works (Intuition & Algorithm)

~~~text
Multiply the head by a complex relation
      |
      v
Conjugate the candidate tail and take the real inner product
      |
      v
Fit positive and negative scores with logistic loss
~~~

### 3. Visual / Diagram

![ComplEx · For h = 1, r = i and t = i, the forward score is one. Reversing the two entities changes its sign.](../diagrams/12_complex.svg)

For h = 1, r = i and t = i, the forward score is one. Reversing the two entities changes its sign.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $h=a+\mathrm i b$ | head with real vectors a and b |
| $r=c+\mathrm i d$ | relation with real vectors c and d |
| $t=u+\mathrm i v$ | tail with real vectors u and v |
| $D_c,D_d$ | diagonal matrices of c and d |
| $y$ | label plus or minus one |

$$
s=\operatorname{Re}\sum_j h_jr_j\overline{t_j}=\sum_j\left[c_j(a_ju_j+b_jv_j)+d_j(a_jv_j-b_ju_j)\right]\tag{1}
$$

Conjugation negates the tail's imaginary part. After expanding the product, terms with two imaginary factors contribute real numbers. The term weighted by c is symmetric and the term weighted by d is antisymmetric. The same calculation uses only real blocks.

$$
s=[a^\top\ b^\top]\begin{bmatrix}D_c&D_d\\-D_d&D_c\end{bmatrix}\begin{bmatrix}u\\v\end{bmatrix},\qquad L=\log(1+\exp(-ys))\tag{2}
$$

Differentiate the logistic loss to obtain $\partial L/\partial s=-y\sigma(-ys)$. Backpropagate through the real factors, typically adding an embedding penalty. Unlike a pure rotation, relation magnitudes are free and the score is an inner product.

#### Worked example

Multiply **Relation block** by **Tail and head**. Predict the shape of **Transformed vectors** and compute its top-left entry.

![Relation block times Tail and head gives Transformed vectors](../diagrams/matrix/12_complex.svg)

$$
\begin{bmatrix}0&1\\-1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0&1\\1&0\end{bmatrix}=\begin{bmatrix}1&0\\0&-1\end{bmatrix}\tag{3}
$$

The first entry is $(0)(0) + (1)(1)=1$. Dot the first column with the real head (1,0) to obtain one. Dot the second with (0,1) to obtain minus one. The sign convention follows from conjugating the tail.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Embedding width | latent interactions | relations underfit | large tables memorize |

**Strength.** A diagonal complex score handles asymmetric links efficiently.

**Assumptions and limitations.** Negative sampling can mislabel missing facts. Complex vectors require two real tables.

**Time and space.** With k complex coordinates a triple takes $O(k)$ time and n entities require $2nk$ real entries.

### 6. Practical Checks & Companion Notebook

**Experiment.** Construct all pair scores using complex arithmetic and verify them with a real block matrix.

**Sanity check.** The purely imaginary relation produces a skew-symmetric matrix with zero diagonal.

[Open the problem set](../notebooks/12_complex.ipynb)

### 7. Interview / Exam One-Liners & Connections

**What if all relation vectors are real?**

<details>
<summary>Worked solution</summary>

The antisymmetric term disappears. Both real and imaginary entity coordinates can still contribute to the symmetric term.

</details>

**Related topics.** [RotatE](../notes/11_rotate.md) · [DistMult](../notes/13_distmult.md)

Further reading · [ComplEx](https://arxiv.org/abs/1606.06357)
