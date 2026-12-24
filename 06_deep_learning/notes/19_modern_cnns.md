# 06.2i · Modern CNN Design

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/19_modern_cnns.md) · [Full lecture](../lectures/19_modern_cnns.md) · [Problem set](../notebooks/19_modern_cnns.ipynb)

### 1. The Big Picture (What & Why)

**How can a local filter use information from the entire image?**

A pale patch can represent snow or a reflection. Whole-image context can change which feature channels deserve emphasis.

Modern CNN designs combine learned feature gates, revised block designs and systematic searches over architecture choices.

### 2. How It Works (Intuition & Algorithm)

Pool each channel over locations to obtain an image summary. Feed the summary through a bottleneck and multiply each channel by its gate.

~~~text
spatial features
   |
   +--> global summary
   |
   +--> channel gate
   |
   +--> rescale features
~~~

### 3. Visual / Diagram

![spatial features → global summary → channel gate → rescale features](../diagrams/19_modern_cnns.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | L positions by C channels |
| $s$ | channel summary |
| $W_1,W_2$ | bottleneck weights |
| $g$ | gate column |
| $L,C$ | location and channel counts |
| $Y$ | gated features |
| $\sigma$ | logistic sigmoid |

$$
s=X^\top\mathbf1/L,\quad g=\sigma(W_2\operatorname{ReLU}(W_1s))\tag{1}
$$

SENet squeezes each map to one number, then predicts sigmoid gates. CBAM also uses pooled maxima and a spatial attention stage. Broadcasting channel weights multiplies every row by one diagonal map.

$$
Y=X\operatorname{diag}(g)\tag{2}
$$

ConvNeXt revisits convolutional blocks with large depthwise filters, layer normalization and channel MLPs. RegNet studies structured stage widths. NASNet searches for reusable normal and reduction cells. These choices concern architecture design, separate from the per-image gate.

**Key assumptions.** Channel averaging assumes that a global summary carries useful information. Two different spatial arrangements can have the same summary.

#### From a single gate to two gates

A squeeze-and-excitation block (SENet) shares the channel weights at every location. CBAM first gates channels and then learns a spatial mask from channel summaries. For an $L\times C$ feature matrix $X$, channel weights $g$ and spatial weights $a$ give

$$
X_1=X\operatorname{diag}(g),\qquad X_2=\operatorname{diag}(a(X_1))X_1.\tag{3}
$$

For fixed gates the weight at location $i$, channel $j$ factors as $a_i g_j$. The gate depends on the image, so the full map remains nonlinear.

#### Worked example

Find entry $(1,1)$ of **Reweighted** by pairing the first row of **Features** with the first column of **Gates**. Predict the output shape first.

![Features times Gates gives Reweighted.](../diagrams/matrix/19_modern_cnns.svg)

$$
\begin{bmatrix}2&0\\0&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1/4&0\\0&3/4\end{bmatrix}=\begin{bmatrix}1/2&0\\0&3\end{bmatrix}\tag{4}
$$

The first entry is $(2)(1/4) + (0)(0)=1/2$. Output entries .5 and 3 show how the same gate acts at every location in a channel.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Reduction ratio | gate bottleneck compression | large gating MLP | loss of channel interactions |

**Strength.** Global information reaches every location.

**Limitation.** A saturated gate can suppress gradients.

**Time and space.** With bottleneck width $h$, squeezing and gating cost $O(LC+Ch)$ time and $O(Ch)$ parameters.

### 6. Practical Checks & Companion Notebook

**Experiment.** Implement a small squeeze-and-excitation gate and test what happens after permuting two spatial positions.

**Sanity check.** The gate should be identical while the gated outputs follow the permutation.

[Open the problem set](../notebooks/19_modern_cnns.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Can a channel gate recover spatial arrangement from the average alone?

<details>
<summary>Worked argument</summary>

For a permutation $P$ of positions, $(PX)^\top\mathbf1=X^\top\mathbf1$. A gate based only on this summary must be identical. A spatial attention branch can incorporate local arrangement.

</details>

**Related topics.** [Efficient CNNs](../notes/18_efficient_cnns.md) · [Attention Mechanisms](../notes/33_attention.md)
