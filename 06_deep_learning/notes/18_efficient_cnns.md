# 06.2h · Efficient CNNs

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/18_efficient_cnns.md) · [Full lecture](../lectures/18_efficient_cnns.md) · [Problem set](../notebooks/18_efficient_cnns.ipynb)

### 1. The Big Picture (What & Why)

**How should a limited computation budget be spent?**

A classifier running on a small device must balance resolution, width and depth. Shrinking one stage can move the bottleneck elsewhere.

Efficient CNNs restructure spatial filtering and scale several dimensions together.

### 2. How It Works (Intuition & Algorithm)

Expand narrow features, filter spatially one channel at a time and project back. If the expansion has width $h$ and the output has width $d$, the three linear stages use $ch$, $k^2h$ and $hd$ weights for a square filter of side $k$. At $n$ sites with stride one, multiply the sum by $n$ for the multiply count. Count spatial and pointwise costs separately.

~~~text
input channels
   |
   +--> expand or squeeze
   |
   +--> spatial filtering
   |
   +--> project outputs
~~~

### 3. Visual / Diagram

![input channels → expand or squeeze → spatial filtering → project outputs](../diagrams/18_efficient_cnns.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by c features |
| $E,P$ | expansion and projection |
| $D$ | depthwise convolution |
| $a,b,r$ | depth, width and image scaling |
| $Y$ | projected feature rows |

$$
Y=D(XE)P\tag{1}
$$

MobileNet v1 separates depthwise and pointwise filtering. V2 uses expansion, depthwise filtering and a linear bottleneck with a skip when compatible. V3 adds searched blocks and channel gating. SqueezeNet squeezes channels before expansion. ShuffleNet mixes grouped channels by permutation.

$$
\frac{\text{dense convolution work after scaling}}{\text{original work}}\approx ab^2r^2\tag{2}
$$

Depth changes the number of layers. Width changes both input and output channels. Resolution changes both spatial dimensions. EfficientNet scales these factors jointly. EfficientNetV2 also uses fused early blocks and progressive learning.

**Key assumptions.** The scaling calculation assumes fixed kernel sizes and dense filters. Memory transfers and hardware parallelism can change latency.

#### Choosing a lightweight block

**MobileNet v1** separates spatial and channel filtering. **v2** expands a narrow vector, filters depthwise, then projects linearly back to narrow width. **v3** adds searched blocks, channel gates and hardware-friendly nonlinearities. **ShuffleNet** permutes channels between grouped pointwise filters so later groups receive information from several earlier groups. **SqueezeNet** reduces width before parallel pointwise and spatial expansions.

In the original **EfficientNet** scaling rule, depth, width and resolution grow by $\alpha^\phi,\beta^\phi,\gamma^\phi$ with scale index $\phi$. For dense convolutions the approximate compute multiplier is $(\alpha\beta^2\gamma^2)^\phi$. This explains why the three factors cannot be tuned independently under a fixed budget.

#### Worked example

Find entry $(1,1)$ of **Shuffled values** by pairing the first row of **Permutation** with the first column of **Channel vector**. Predict the output shape first.

![Permutation times Channel vector gives Shuffled values.](../diagrams/matrix/18_efficient_cnns.svg)

$$
\begin{bmatrix}1&0&0&0\\0&0&1&0\\0&1&0&0\\0&0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\\3\\4\end{bmatrix}=\begin{bmatrix}1\\3\\2\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(2) + (0)(3) + (0)(4)=1$. After shuffling, each adjacent pair draws from the two original groups. This rearrangement itself adds no learned weights.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Expansion ratio | intermediate channels | tight bottleneck | high memory traffic |

**Strength.** Compact blocks suit constrained hardware.

**Limitation.** Operation counts alone cannot rank architectures.

**Time and space.** Depthwise plus pointwise work is $O(nc(k^2+d))$ for $d$ outputs with $c(k^2+d)$ weights.

### 6. Practical Checks & Companion Notebook

**Experiment.** Check shuffle invertibility. Compare uniform scaling of depth, width and resolution with width-only scaling.

**Sanity check.** A permutation preserves squared length. Scaling all dimensions by the same factor grows dense convolution work to its fifth power.

[Open the problem set](../notebooks/18_efficient_cnns.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why might a theoretically cheaper block run more slowly?

<details>
<summary>Worked argument</summary>

A depthwise filter reuses each loaded channel across fewer output channels. Memory traffic and launch overhead can dominate. Count multiplies, then measure latency on the intended hardware at the same batch size.

</details>

**Related topics.** [Convolution Variants](../notes/12_convolution_variants.md) · [Modern CNN Design](../notes/19_modern_cnns.md)
