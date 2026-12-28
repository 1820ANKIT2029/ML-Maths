# 06.1g · Layer Normalization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/07_layer_norm.md) · [Full lecture](../lectures/07_layer_norm.md) · [Problem set](../notebooks/07_layer_norm.ipynb)

### 1. The Big Picture (What & Why)

**How can one token be normalized without its neighbors?**

A token arriving alone during generation cannot rely on a representative batch of other tokens.

Layer normalization centers and scales features within each token independently.

### 2. How It Works (Intuition & Algorithm)

Read across each token row. Normalize its features together, then apply the same featurewise gains and shifts at every position.

~~~text
token row
   |
   +--> subtract row mean
   |
   +--> normalize length
   |
   +--> affine map
~~~

### 3. Visual / Diagram

![token row → subtract row mean → normalize length → affine map](../diagrams/07_layer_norm.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d token rows |
| $C$ | d by d centering matrix |
| $v$ | n row variances |
| $\gamma,\beta$ | feature parameters |
| $\epsilon$ | stabilizer |
| $U,Y$ | centered and transformed rows, both n by d |

$$
C=I-\mathbf1\mathbf1^\top/d,\qquad U=XC\tag{1}
$$

Right multiplication centers rows. Set $v=(U\odot U)\mathbf1/d$. Scale each row before applying the same learned feature transformation.

$$
Y=\operatorname{diag}((v+\epsilon)^{-1/2})U\operatorname{diag}(\gamma)+\mathbf1\beta^\top\tag{2}
$$

Changing another token cannot change these moments. Row means vanish before the final affine map. With nonuniform feature scales the final output can have nonzero mean.

**Key assumptions.** The normalized features must belong to the same example or token. For padded sequences make sure the selected axes exclude other positions.

#### Worked example

Find entry $(1,1)$ of **Centered tokens** by pairing the first row of **Tokens** with the first column of **Feature centering**. Predict the output shape first.

![Tokens times Feature centering gives Centered tokens.](../diagrams/matrix/07_layer_norm.svg)

$$
\begin{bmatrix}1&3\\6&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&-1/2\\-1/2&1/2\end{bmatrix}=\begin{bmatrix}-1&1\\2&-2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/2) + (3)(-1/2)=-1$. Rows become $(-1,1)$ and $(2,-2)$. Their variances are 1 and 4 even if the rows are processed separately.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Normalized width | features sharing statistics | information loss | mixes unrelated axes |

**Strength.** Works with one example.

**Limitation.** Absolute offsets can be meaningful and are removed.

**Time and space.** A reduction and rescale cost $O(nd)$ time and $O(n)$ saved moments plus parameters.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare row and column normalization while adding a common offset to the first row.

**Sanity check.** Row normalization absorbs the shift. Column normalization may change the other row as well.

[Open the problem set](../notebooks/07_layer_norm.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why can layer normalization erase a scalar signal?

<details>
<summary>Worked argument</summary>

For one feature the centering matrix is zero and $v=0$. A positive $\epsilon$ keeps the division defined. The normalized value always equals the learned shift. A residual branch can still carry the original input around the normalization.

</details>

**Related topics.** [Batch Normalization](../notes/06_batch_norm.md) · [Transformer Building Blocks](../notes/35_transformer_blocks.md)
