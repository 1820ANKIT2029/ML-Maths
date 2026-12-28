# 06.2g · Advanced CNN Architectures

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/17_advanced_cnns.md) · [Full lecture](../lectures/17_advanced_cnns.md) · [Problem set](../notebooks/17_advanced_cnns.ipynb)

**Syllabus coverage.** Advanced Architectures (ResNet, ResNeXt, WideResNet, Inception v2-v4/Inception-ResNet, DenseNet)

## 1. Which information survives when paths meet?

One design adds a correction to an image representation. Another preserves every earlier channel and gives later filters access to all of them.

Advanced CNNs trade depth, channel width and branch count against the cost of retaining intermediate features.

![input tensor → parallel transforms → add or concatenate → mix features](../diagrams/17_advanced_cnns.svg)

## 2. Mathematical formulation

Draw the branch outputs side by side. Decide whether they will occupy the same feature coordinates through addition or acquire separate coordinates by concatenation.

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by c features |
| $F_j$ | branch with shortcut width for addition or $k$ new channels for concatenation |
| $g$ | branch count |
| $k$ | new channels per dense layer |
| $H_l,c_l$ | dense block features and their channel count at layer l |
| $L$ | layer count |

$$
Y=X+\sum_{j=1}^g F_j(X),\qquad H_l=[H_{l-1},F_l(H_{l-1})]\tag{1}
$$

At a merge, addition keeps the width fixed. Concatenation retains the original rows alongside new channels. Repeating a concatenation adds a fixed number of channels each time.

$$
c_l=c_0+lk,\qquad \sum_{l=1}^L k c_{l-1}=Lkc_0+k^2L(L-1)/2\tag{2}
$$

This counts input-output channel pairs in a simple dense stack. Multiply by spatial kernel area for the number of weights. Bottlenecks change this growth.

**Key assumptions.** The dense channel count assumes each block appends exactly k channels without an intervening compression stage.

#### Depth, width and number of paths

**ResNet** adds a learned residual to a shortcut. If shapes change, use a projection $XW_s$ with appropriate spatial sampling. **WideResNet** increases the channel count. **ResNeXt** increases the number of parallel transformations, called cardinality. **DenseNet** appends features, so a growth rate of $k$ adds $k$ channels at every layer within a block.

**Inception v2/v3** explore factorized filters, including replacing a square filter by successive thin ones. **Inception v4** regularizes the branch layout across stages. **Inception-ResNet** projects the concatenation to the shortcut width before adding. Addition requires compatible channel counts. Concatenation only requires matching non-channel axes.

## 3. A worked example

Find entry $(1,1)$ of **Residual sums** by pairing the first row of **Joined features** with the first column of **Mixing map**. Predict the output shape first.

![Joined features times Mixing map gives Residual sums.](../diagrams/matrix/17_advanced_cnns.svg)

$$
\begin{bmatrix}1&3\\2&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}4\\6\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (3)(1)=4$. The sum produces 4 and 6. A learned projection of concatenated features can reproduce this sum or keep the individual channels separate.

## 4. How does the gradient split at each kind of merge?

For $y=u+v$ both inputs receive the full gradient. For $y=[u,v]$ each input receives its associated slice. Indeed $g^\top(du+dv)=g^\top du+g^\top dv$, whereas the inner product for concatenation is $g_u^\top du+g_v^\top dv$ for the corresponding slices of $g$.

### Can a bottleneck save parameters while preserving shortcut shape?

For width $C$ use two pointwise projections around a $3\times3$ filter of width $C/4$. Ignore biases.

$$
2C(C/4)+9(C/4)^2=17C^2/16.\tag{4}
$$

The shortcut still has width $C$. A single full-width spatial filter takes $9C^2$ weights. The bottleneck saves parameters by limiting intermediate feature dimension.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Growth rate | new channels per block | limited novelty | large activations |

**Strength.** Short routes help feature reuse.

**Limitation.** Dense connectivity can require considerable activation memory.

**Time and space.** A direct dense stack stores $O(n(c_0+Lk))$ feature entries and performs the channel work above at every site.

## 6. Experiment

Trace channel counts and cumulative weight counts as you deepen a plain dense stack. Compare a fixed-width residual stack.

<details>
<summary>Interpret the result</summary>

Count only the specified one-by-one layers. These counts are not full published models.

</details>

## 7. Problem set

1. How does the gradient split at each kind of merge?
2. Find entry $(1,1)$ of **Residual sums** by pairing the first row of **Joined features** with the first column of **Mixing map**. Predict the output shape first.
3. Trace channel counts and cumulative weight counts as you deepen a plain dense stack. Compare a fixed-width residual stack.

[Work through the calculations](../notebooks/17_advanced_cnns.ipynb) · [Residual Connections](../notes/10_residual_connections.md) · [Efficient CNNs](../notes/18_efficient_cnns.md)

Further reading · [Research paper · arXiv 1608.06993](https://arxiv.org/abs/1608.06993)
