# 06.2f · Classic CNN Architectures

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/16_classic_cnns.md) · [Full lecture](../lectures/16_classic_cnns.md) · [Problem set](../notebooks/16_classic_cnns.ipynb)

### 1. The Big Picture (What & Why)

**How did early CNNs gain context without enormous filters?**

A digit may be recognizable from a few strokes. A photograph requires features spanning several spatial scales.

Classic CNNs combine local filters and successive reductions. Their differences reveal the cost of large kernels, depth and parallel branches.

### 2. How It Works (Intuition & Algorithm)

Track spacing and coverage independently as each filter moves across the preceding map. A stride changes the spacing seen by later layers.

~~~text
image
   |
   +--> local filters
   |
   +--> deeper features
   |
   +--> class scores
~~~

### 3. Visual / Diagram

![image → local filters → deeper features → class scores](../diagrams/16_classic_cnns.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $k_l,s_l$ | kernel and stride at layer l |
| $R_l$ | receptive width |
| $J_l$ | spacing in input pixels |
| $P$ | flattened patch rows |
| $W$ | filter bank |
| $H_l,f$ | layer output and activation |

$$
H_l=f(P(H_{l-1})W_l),\qquad J_l=s_lJ_{l-1}\tag{1}
$$

LeNet-5 alternated convolution and subsampling. AlexNet used a relatively coarse early stride and ReLU. ZFNet visualized responses and refined early sampling. VGG stacked small filters. GoogLeNet used parallel Inception branches with channel reductions.

$$
R_l=R_{l-1}+(k_l-1)J_{l-1},\qquad R_0=J_0=1\tag{2}
$$

Each extra tap extends coverage by one previous spacing. Two stride-one 3 by 3 layers therefore span five pixels per side. An intervening activation adds a nonlinearity that a single linear filter lacks.

**Key assumptions.** The receptive-field recurrence assumes unit dilation and counts maximum theoretical support. It does not measure the influence of individual pixels.

#### Read the architecture through its receptive field

**LeNet-5** alternates learned filters and subsampling. **AlexNet** used a large stride early and ReLUs at scale. **ZFNet** visualized intermediate features and reduced early filter size and stride to preserve detail. **VGG** stacks small filters. **GoogLeNet** concatenates parallel Inception branches and uses pointwise projections to limit the cost of spatial filters.

With input width $C$, output width $D$ and bottleneck width $b$, a $3\times3$ branch costs $9CD$ weights directly or $Cb+9bD$ with a preceding $1\times1$ bottleneck. For $C=D=64,b=16$, this reduces 36,864 weights to 10,240 before biases.

#### Worked example

Find entry $(1,1)$ of **Path counts** by pairing the first row of **First map transpose** with the first column of **Output weights**. Predict the output shape first.

![First map transpose times Output weights gives Path counts.](../diagrams/matrix/16_classic_cnns.svg)

$$
\begin{bmatrix}1&0\\1&1\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}1\\2\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(1)=1$. Two consecutive width-two sums produce one weighted sum with coefficients 1, 2 and 1. The central pixel reaches the output along two paths.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Early stride | feature spacing | expensive early maps | lost fine structure |

**Strength.** Stacked filters reuse local patterns.

**Limitation.** A nominal receptive field does not imply equal influence at every pixel.

**Time and space.** A width-preserving layer at $L$ sites costs $O(Lk^2C^2)$ with $k^2C^2$ weights.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare receptive width with and without an early stride. Recover the paths to three input pixels from two overlapping sums.

**Sanity check.** Paths overlap in the middle. A larger first stride increases spacing for all later filters.

[Open the problem set](../notebooks/16_classic_cnns.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Do two small kernels always save parameters?

<details>
<summary>Worked argument</summary>

At fixed channel width $C$, two 3 by 3 layers cost $18C^2$ weights versus $25C^2$ for one 5 by 5 layer. With unequal intermediate width $h$, the two-layer count is $18Ch$, which can exceed the large-kernel count.

</details>

**Related topics.** [Convolutional Neural Networks](../notes/11_cnn.md) · [Advanced CNN Architectures](../notes/17_advanced_cnns.md)
