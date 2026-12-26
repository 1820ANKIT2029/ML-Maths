# 16.2 · Efficient Architectures

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_efficient_architectures.md) · [Lecture](../lectures/02_efficient_architectures.md) · [Notebook](../notebooks/02_efficient_architectures.ipynb)

## 1. What computation does a depthwise-separable convolution give up to become cheaper?

An efficient architecture changes the structure of the model before or during training. A depthwise-separable block first extracts a spatial feature independently from each channel and then mixes channels at each location. A dense convolution can choose a different spatial pattern for every input–output channel pair.

1. Extract a local patch from each input channel and apply a channel-specific filter.
2. Mix the resulting scalars with a pointwise matrix shared across output positions.
3. Compare task quality, intermediate storage and actual device latency against a dense block.

~~~text
One spatial patch             depthwise          pointwise
channel 1  [k x k] --- f1 ---> z1 ---+
channel 2  [k x k] --- f2 ---> z2 ---+--> [z1 z2 z3] P --> [y1 y2]
channel 3  [k x k] --- f3 ---> z3 ---+
                                  P has three rows and two columns
~~~

![Three spatial filters produce three intermediate values. Two output channels can mix these values differently, but each receives the same spatial summary from a given input channel.](../diagrams/02_efficient_architectures.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $H,W$ | output height and width |
| $S$ | number of output positions, equal to HW for one image |
| $k,p$ | square kernel side and number of entries p equal to k squared |
| $C,F$ | input and output channel counts |
| $X_c$ | S by p matrix of patches from input channel c |
| $K_c$ | p by F dense filter block for input channel c |
| $d_c$ | p-vector of depthwise weights for channel c |
| $P$ | C by F pointwise mixing matrix |
| $Z,Y$ | S by C intermediate features and S by F outputs |

Ignore biases and nonlinearities to isolate the linear operators. At each position a dense layer flattens the k by k patch of each input channel and takes a separate dot product for every output channel. Stack positions as rows.

$$
Y_{\rm dense}=\sum_{c=1}^C X_cK_c,\qquad Z_{:c}=X_cd_c,\qquad Y_{\rm sep}=ZP=\sum_{c=1}^C X_cd_cP_{c:}.\tag{1}
$$

Thus each effective filter block is an outer product $d_cP_{c:}$ and has rank at most one. Every output gets a scalar multiple of the same spatial filter for that input channel. A dense block can have rank up to $\min(p,F)$.

$$
M_{\rm dense}=SpCF,\qquad M_{\rm sep}=S(pC+CF),\qquad
\frac{M_{\rm sep}}{M_{\rm dense}}=\frac1F+\frac1{k^2}.\tag{2}
$$

M counts multiply–accumulates (MACs). The first term of the separable cost buys one p-entry filter per channel per position. The second buys F dot products of length C. Dividing by S gives the parameter counts because weights are shared across positions. This comparison uses one depthwise filter per input and the same output geometry.

## 3. A worked example

Multiply **Spatial responses** by **Pointwise weights**. What shape should **Mixed features** have? Calculate its first entry before continuing.

![Spatial responses times Pointwise weights gives Mixed features](../diagrams/matrix/02_efficient_architectures.svg)

$$
\begin{bmatrix}1&2&-1\\0&3&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0.5&1\\1&-1\end{bmatrix}=\begin{bmatrix}1&3\\2.5&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (2)(0.5) + (-1)(1)=1$. Each row is an output location. At location two the responses (0,3,1) produce (2.5,2). The same pointwise weights apply at every spatial position. Negative weights can subtract channel evidence.

#### When do the savings matter?

Take $k=3$, $C=32$, $F=64$ and a 28 by 28 output. The dense layer uses 18,432 weights. The separable layer uses 288 spatial weights and 2,048 mixing weights. Its MAC ratio is $1/64+1/9\approx0.127$. This is about 7.9 times fewer MACs, before considering memory traffic or kernel efficiency.

At $k=1$ the ratio becomes $1+1/F$. In that case the extra depthwise stage costs more than the original linear map. An efficiency argument must specify the kernel geometry.

## 4. Extending the model

### Best approximation at a chosen multiplier

Allow m depthwise filters for each original input channel. For each channel write $K_c=U_c\Sigma_cV_c^\top$. Split its rank-m approximation into $D_c=U_{c,m}\Sigma_{c,m}$ and $P_c=V_{c,m}^\top$. The first matrix has p rows and m columns, and the second has m rows and F columns.

$$
\hat Y=\sum_{c=1}^C (X_cD_c)P_c,\qquad
\sum_c \|K_c-D_cP_c\|_F^2=\sum_c\sum_{j>m}\sigma_{cj}^2.\tag{4}
$$

The squared kernel error separates across channels, so each truncated decomposition is optimal for its own block. Activation errors can interact across channels. The kernel-optimal factors need not minimize downstream task loss. Fit or fine-tune on training data and compare with the same validation distribution.

$$
\frac{M_m}{M_{\rm dense}}=m\left(\frac1F+\frac1p\right).\tag{5}
$$

With a 3 by 3 kernel and six outputs, multiplier three uses about 83 percent of dense MACs. Four already exceeds the dense cost.

### Why shuffle channels?

For a one-by-one layer split into g equal groups, assume C and F are divisible by g. Each group has $C/g$ inputs and $F/g$ outputs, so the total is $CF/g$ weights. The matrix is block diagonal. Two such layers with the same grouping keep the groups separate.

$$
Y=XW_1\Pi W_2.\tag{6}
$$

Here rows of X are positions, $W_1,W_2$ are compatible grouped projections and $\Pi$ is a fixed permutation matrix. Choose the permutation to interleave channels from different first-layer groups. The second layer can then combine information from those groups. Permuting does not add trainable weights, but a runtime may need to reorder memory.

### Compare bottlenecks with inverted residuals

Let C be input width, F output width and b an internal width. A conventional bottleneck with pointwise reduction, dense spatial processing and pointwise expansion uses $Cb+pb^2+bF$ weights. In an inverted block the expanded width is $eC$ for expansion ratio e. Replace the central dense operation with depthwise filtering.

$$
N_{\rm inverted}=eC^2+peC+eCF.\tag{7}
$$

This assumes both pointwise projections are present. A residual addition requires compatible shape and stride. Leaving the last narrow projection linear avoids collapsing distinct negative coordinates to the same zero under a final rectifier.

### Scaling a family

If depth, width and input resolution scale by $a^\phi,b^\phi,c^\phi$, respectively, the cost of dense spatial layers scales approximately as $(ab^2c^2)^\phi$. Depthwise terms scale closer to $(abc^2)^\phi$. A budget that doubles for each unit of $\phi$ suggests $ab^2c^2\approx2$ for a dense-dominated network. Recompute the actual shapes, memory and latency after rounding to supported widths.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Depth multiplier | filters per input channel | cannot capture varied spatial patterns | erodes factorization savings |
| Group count | channel partitions | near-dense arithmetic | little cross-group mixing |
| Expansion ratio | inverted block internal width | limits feature diversity | large activation buffers |

**Strengths**

- Structural changes reduce arithmetic without an irregular sparse mask.
- Independent controls over spatial processing and mixing permit targeted capacity changes.

**Limitations**

- A rank constraint can remove a necessary feature direction.
- Depthwise layers can be limited by data movement even with low MAC counts.

**Time and space.** The two linear stages require $O(SpC+SCF)$ forward work and $pC+CF$ weights. A materialized intermediate needs SC elements. Training also forms input and weight gradients of the same asymptotic order. A patch-matrix implementation may require $SpC$ extra entries, which an optimized direct kernel can avoid.

| Concept | How it works and what to check |
|---|---|
| **1. Depthwise-separable convolution** | Apply independent spatial filters and then mix channels with a one-by-one convolution. |
| **2. Grouped convolution** | Partition input and output channels into matching groups to reduce connectivity and arithmetic. |
| **3. Channel shuffle** | Permute outputs between grouped layers so the next group receives signals from several earlier groups. |
| **4. Bottleneck blocks** | Use a narrow intermediate width to reduce the cost of a dense spatial convolution between pointwise layers. |
| **5. Inverted residuals and linear bottlenecks** | Expand a narrow input, filter the expanded channels, then project back without clipping the narrow output. Add a skip when shapes permit. |
| **6. Compound scaling** | Allocate a compute budget across resolution, width and depth. Check actual operator costs and activation sizes after rounding. |

## 6. Engineering case and experiment

An image filter on a phone has three input channels and six outputs. A separable approximation may be adequate for smooth textures but poor when a single channel needs independent horizontal and vertical detectors. Compare one and two spatial directions on the same held-out examples. A nonlinearity between the stages changes the function and invalidates the exact linear equivalence used here.

**Lab.** Implement dense and separable convolution on synthetic image patches. Approximate each dense filter block with one or more singular directions and compare output distortion with the MAC budget.

**Check.** Verify that an exactly separable kernel produces matching outputs. A full-rank per-channel decomposition should recover a general dense kernel up to rounding. Actual latency needs a benchmark on the intended device.

## 7. Problems for review

**1. For a 3 by 3 convolution with 32 inputs and 64 outputs, what fraction of separable weights is pointwise?**

<details>
<summary>Worked solution</summary>

The fraction is $2048/2336=64/73$, about 87.7 percent. The mixing stage dominates the weight count.

</details>

**2. What is the smallest multiplier that can represent a given dense kernel exactly in this linear model?**

<details>
<summary>Worked solution</summary>

It is the maximum rank of the individual channel blocks. Each block needs at least its rank in outer products, and SVD constructs that many.

</details>

**3. Does halving width always quarter computation?**

<details>
<summary>Worked solution</summary>

Only terms quadratic in width shrink that way when both channel counts halve. Depthwise spatial terms scale linearly and input or output widths can be fixed.

</details>

[Open the problem set](../notebooks/02_efficient_architectures.ipynb) · [Model Compression](../notes/01_model_compression.md) · [Inference Optimization](../notes/03_inference_optimization.md) · [Hardware Acceleration](../notes/04_hardware_acceleration.md)

Further reading · [MobileNets](https://arxiv.org/abs/1704.04861) · [MobileNetV2](https://arxiv.org/abs/1801.04381) · [EfficientNet](https://arxiv.org/abs/1905.11946) · [ShuffleNet](https://arxiv.org/abs/1707.01083)
