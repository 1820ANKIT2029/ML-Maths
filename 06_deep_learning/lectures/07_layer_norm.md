# 06.1g · Layer Normalization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/07_layer_norm.md) · [Full lecture](../lectures/07_layer_norm.md) · [Problem set](../notebooks/07_layer_norm.ipynb)

**Syllabus coverage.** Layer Normalization

## 1. How can one token be normalized without its neighbors?

A token arriving alone during generation cannot rely on a representative batch of other tokens.

Layer normalization centers and scales features within each token independently.

![token row → subtract row mean → normalize length → affine map](../diagrams/07_layer_norm.svg)

## 2. Mathematical formulation

Read across each token row. Normalize its features together, then apply the same featurewise gains and shifts at every position.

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

## 3. A worked example

Find entry $(1,1)$ of **Centered tokens** by pairing the first row of **Tokens** with the first column of **Feature centering**. Predict the output shape first.

![Tokens times Feature centering gives Centered tokens.](../diagrams/matrix/07_layer_norm.svg)

$$
\begin{bmatrix}1&3\\6&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&-1/2\\-1/2&1/2\end{bmatrix}=\begin{bmatrix}-1&1\\2&-2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/2) + (3)(-1/2)=-1$. Rows become $(-1,1)$ and $(2,-2)$. Their variances are 1 and 4 even if the rows are processed separately.

## 4. Why can layer normalization erase a scalar signal?

For one feature the centering matrix is zero and $v=0$. A positive $\epsilon$ keeps the division defined. The normalized value always equals the learned shift. A residual branch can still carry the original input around the normalization.

### Can centering change a nearest-neighbor comparison?

Take $x=(1,3)$ and $y=(11,13)$. Compare their distance before and after multiplying by the two-feature centering matrix.

$$
\|x-y\|_2=10\sqrt2,\qquad xC=yC=(-1,1).\tag{4}
$$

Both normalized vectors coincide, even after shared learned gains and shifts. A residual path can preserve the discarded mean if it matters to the task.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Normalized width | features sharing statistics | information loss | mixes unrelated axes |

**Strength.** Works with one example.

**Limitation.** Absolute offsets can be meaningful and are removed.

**Time and space.** A reduction and rescale cost $O(nd)$ time and $O(n)$ saved moments plus parameters.

## 6. Experiment

Compare row and column normalization while adding a common offset to the first row.

<details>
<summary>Interpret the result</summary>

Row normalization absorbs the shift. Column normalization may change the other row as well.

</details>

## 7. Problem set

1. Why can layer normalization erase a scalar signal?
2. Find entry $(1,1)$ of **Centered tokens** by pairing the first row of **Tokens** with the first column of **Feature centering**. Predict the output shape first.
3. Compare row and column normalization while adding a common offset to the first row.

[Work through the calculations](../notebooks/07_layer_norm.ipynb) · [Batch Normalization](../notes/06_batch_norm.md) · [Transformer Building Blocks](../notes/35_transformer_blocks.md)

Further reading · [Research paper · arXiv 1607.06450](https://arxiv.org/abs/1607.06450)
