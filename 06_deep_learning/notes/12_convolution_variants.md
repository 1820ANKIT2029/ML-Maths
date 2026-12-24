# 06.2b · Convolution Variants

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/12_convolution_variants.md) · [Full lecture](../lectures/12_convolution_variants.md) · [Problem set](../notebooks/12_convolution_variants.ipynb)

### 1. The Big Picture (What & Why)

**Can filtering and channel mixing be separated?**

An image has several color channels. Finding an edge in each channel and combining the results can cost less than learning every spatial and color interaction jointly.

Convolution variants control which positions and channels interact. Their parameter savings impose structural constraints.

### 2. How It Works (Intuition & Algorithm)

Decide which spatial offsets and channel pairs interact. Count the coefficients needed by those interactions before comparing implementations.

~~~text
spatial patches
   |
   +--> channel filters
   |
   +--> pointwise mixing
   |
   +--> outputs
~~~

### 3. Visual / Diagram

![spatial patches → channel filters → pointwise mixing → outputs](../diagrams/12_convolution_variants.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Features** by pairing the first row of **Filtered channels** with the first column of **Pointwise mix**. Predict the output shape first.

![Filtered channels times Pointwise mix gives Features.](../diagrams/matrix/12_convolution_variants.svg)

$$
\begin{bmatrix}1&3\\2&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1\\1&-1\end{bmatrix}=\begin{bmatrix}4&-2\\6&-2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (3)(1)=4$. Each pixel becomes a channel sum and a difference. Spatial interactions have already happened in the preceding depthwise stage.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Groups | channel partition count | costly mixing | isolated channels |

**Strength.** Separability reduces arithmetic.

**Limitation.** Fewer operations need not mean lower device latency.

**Time and space.** For $L$ locations work scales as $L$ times the corresponding parameter count.

### 6. Practical Checks & Companion Notebook

**Experiment.** Plot weight counts as output width grows. Verify the separable computation by composing both matrices.

**Sanity check.** A pointwise layer increasingly dominates the separable parameter count as output width rises.

[Open the problem set](../notebooks/12_convolution_variants.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** What kernels cannot this separable layer represent?

<details>
<summary>Worked argument</summary>

For one input channel the effective matrix over spatial offsets and output channels is $S_{:c}M_{c:}$, an outer product of rank at most one. Two independent spatial filters for that input channel need a larger intermediate rank.

</details>

**Related topics.** [Convolutional Neural Networks](../notes/11_cnn.md) · [Efficient CNNs](../notes/18_efficient_cnns.md)
