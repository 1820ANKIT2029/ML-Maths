# 06.2b · Convolution Variants

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/12_convolution_variants.md) · [Full lecture](../lectures/12_convolution_variants.md) · [Problem set](../notebooks/12_convolution_variants.ipynb)

**Syllabus coverage.** Convolution Variants (Standard, 1×1, Depthwise Separable, Dilated/Atrous, Grouped)

## 1. Can filtering and channel mixing be separated?

An image has several color channels. Finding an edge in each channel and combining the results can cost less than learning every spatial and color interaction jointly.

Convolution variants control which positions and channels interact. Their parameter savings impose structural constraints.

![spatial patches → channel filters → pointwise mixing → outputs](../diagrams/12_convolution_variants.svg)

## 2. Mathematical formulation

Decide which spatial offsets and channel pairs interact. Count the coefficients needed by those interactions before comparing implementations.

| Symbol | Meaning and shape |
|---|---|
| $k$ | kernel width |
| $C,D$ | input and output channels |
| $g$ | group count |
| $S_c$ | spatial filter for channel c |
| $M$ | C by D pointwise weights |
| $X,Y$ | input and output features |
| $i,u,c,d$ | site, offset, input and output channel indices |
| $N$ | number of filter weights excluding biases |

$$
Y_{i,d}=\sum_c M_{cd}\sum_{u}S_{uc}X_{i+u,c}\tag{1}
$$

Standard convolution learns a separate filter for each input-output pair. A one-by-one layer only mixes channels at each pixel. Grouping partitions channels. Depthwise convolution with one filter per channel followed by a pointwise layer uses the displayed factorization.

$$
N_{\rm standard}=k^2CD,\quad N_{\rm grouped}=k^2CD/g,\quad N_{\rm sep}=k^2C+CD\tag{2}
$$

These counts omit biases. Dilation instead replaces the offset $u$ by $ru$ at rate $r$. A kernel covers width $1+r(k-1)$ with the original number of taps.

**Key assumptions.** The rank restriction assumes one depthwise filter per input channel with a linear pointwise stage. Both channel counts must be divisible by the group count.

#### Where do channels interact?

An ordinary spatial filter learns every coefficient $K_{ucd}$ independently for offset $u$, input $c$ and output $d$. A $1\times1$ filter uses a single offset, so each pixel row undergoes the same matrix multiplication. Depthwise filtering operates independently per input channel, then the pointwise matrix mixes channels. A grouped filter permits interactions within each of $g$ groups, giving a block diagonal channel matrix per offset. Dilation $r$ samples $i+ru$ instead of $i+u$, widening the field without adding coefficients.

## 3. A worked example

Find entry $(1,1)$ of **Features** by pairing the first row of **Filtered channels** with the first column of **Pointwise mix**. Predict the output shape first.

![Filtered channels times Pointwise mix gives Features.](../diagrams/matrix/12_convolution_variants.svg)

$$
\begin{bmatrix}1&3\\2&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1\\1&-1\end{bmatrix}=\begin{bmatrix}4&-2\\6&-2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (3)(1)=4$. Each pixel becomes a channel sum and a difference. Spatial interactions have already happened in the preceding depthwise stage.

## 4. What kernels cannot this separable layer represent?

For one input channel the effective matrix over spatial offsets and output channels is $S_{:c}M_{c:}$, an outer product of rank at most one. Two independent spatial filters for that input channel need a larger intermediate rank.

### When do separable filters save the most work?

For $k\times k$ filters, $C$ inputs and $D$ outputs, count weights without biases. Divide depthwise plus pointwise cost by dense cost.

$$
\frac{k^2C+CD}{k^2CD}=\frac1D+\frac1{k^2}.\tag{4}
$$

At $k=3,D=64$ the ratio is about 0.127. At $k=1$ it exceeds one, since the spatial stage no longer reduces anything.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Groups | channel partition count | costly mixing | isolated channels |

**Strength.** Separability reduces arithmetic.

**Limitation.** Fewer operations need not mean lower device latency.

**Time and space.** For $L$ locations work scales as $L$ times the corresponding parameter count.

## 6. Experiment

Plot weight counts as output width grows. Verify the separable computation by composing both matrices.

<details>
<summary>Interpret the result</summary>

A pointwise layer increasingly dominates the separable parameter count as output width rises.

</details>

## 7. Problem set

1. What kernels cannot this separable layer represent?
2. Find entry $(1,1)$ of **Features** by pairing the first row of **Filtered channels** with the first column of **Pointwise mix**. Predict the output shape first.
3. Plot weight counts as output width grows. Verify the separable computation by composing both matrices.

[Work through the calculations](../notebooks/12_convolution_variants.ipynb) · [Convolutional Neural Networks](../notes/11_cnn.md) · [Efficient CNNs](../notes/18_efficient_cnns.md)

Further reading · [Research paper · arXiv 1610.02357](https://arxiv.org/abs/1610.02357)
