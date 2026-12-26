# 16.2 · Efficient Architectures

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_efficient_architectures.md) · [Lecture](../lectures/02_efficient_architectures.md) · [Notebook](../notebooks/02_efficient_architectures.ipynb)

### 1. The Big Picture (What & Why)

**What computation does a depthwise-separable convolution give up to become cheaper?**

An efficient architecture changes the structure of the model before or during training. A depthwise-separable block first extracts a spatial feature independently from each channel and then mixes channels at each location. A dense convolution can choose a different spatial pattern for every input–output channel pair.

**Real-world analogy.** Imagine three sound engineers filtering separate microphone tracks. A mixer can change the volume of each filtered track for each listener, but cannot recover a frequency that was removed by every filter.

**Best used for.** Vision models on phones, sensors and edge devices, especially where channel mixing is expensive and the target runtime supports the chosen operators.

### 2. How It Works (Intuition & Algorithm)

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

| Concept | How it works and what to check |
|---|---|
| **1. Depthwise-separable convolution** | Apply independent spatial filters and then mix channels with a one-by-one convolution. |
| **2. Grouped convolution** | Partition input and output channels into matching groups to reduce connectivity and arithmetic. |
| **3. Channel shuffle** | Permute outputs between grouped layers so the next group receives signals from several earlier groups. |
| **4. Bottleneck blocks** | Use a narrow intermediate width to reduce the cost of a dense spatial convolution between pointwise layers. |
| **5. Inverted residuals and linear bottlenecks** | Expand a narrow input, filter the expanded channels, then project back without clipping the narrow output. Add a skip when shapes permit. |
| **6. Compound scaling** | Allocate a compute budget across resolution, width and depth. Check actual operator costs and activation sizes after rounding. |

### 3. Visual / Diagram

![Three spatial filters produce three intermediate values. Two output channels can mix these values differently, but each receives the same spatial summary from a given input channel.](../diagrams/02_efficient_architectures.svg)

Three spatial filters produce three intermediate values. Two output channels can mix these values differently, but each receives the same spatial summary from a given input channel.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Spatial responses** by **Pointwise weights**. What shape should **Mixed features** have? Calculate its first entry before continuing.

![Spatial responses times Pointwise weights gives Mixed features](../diagrams/matrix/02_efficient_architectures.svg)

$$
\begin{bmatrix}1&2&-1\\0&3&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0.5&1\\1&-1\end{bmatrix}=\begin{bmatrix}1&3\\2.5&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (2)(0.5) + (-1)(1)=1$. Each row is an output location. At location two the responses (0,3,1) produce (2.5,2). The same pointwise weights apply at every spatial position. Negative weights can subtract channel evidence.

#### When do the savings matter?

Take $k=3$, $C=32$, $F=64$ and a 28 by 28 output. The dense layer uses 18,432 weights. The separable layer uses 288 spatial weights and 2,048 mixing weights. Its MAC ratio is $1/64+1/9\approx0.127$. This is about 7.9 times fewer MACs, before considering memory traffic or kernel efficiency.

At $k=1$ the ratio becomes $1+1/F$. In that case the extra depthwise stage costs more than the original linear map. An efficiency argument must specify the kernel geometry.

### 5. Key Hyperparameters & Trade-offs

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

### 6. Practical Checks & Companion Notebook

**Experiment.** Implement dense and separable convolution on synthetic image patches. Approximate each dense filter block with one or more singular directions and compare output distortion with the MAC budget.

**Sanity check.** Verify that an exactly separable kernel produces matching outputs. A full-rank per-channel decomposition should recover a general dense kernel up to rounding. Actual latency needs a benchmark on the intended device.

[Open the problem set](../notebooks/02_efficient_architectures.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can a one-by-one layer repair any lost spatial feature?**

<details>
<summary>Worked solution</summary>

No. It can combine existing channel responses, but a discarded direction is unavailable. Additional spatial filters or another block may be needed.

</details>

**Related topics.** [Model Compression](../notes/01_model_compression.md) · [Inference Optimization](../notes/03_inference_optimization.md) · [Hardware Acceleration](../notes/04_hardware_acceleration.md)

Further reading · [MobileNets](https://arxiv.org/abs/1704.04861) · [MobileNetV2](https://arxiv.org/abs/1801.04381) · [EfficientNet](https://arxiv.org/abs/1905.11946) · [ShuffleNet](https://arxiv.org/abs/1707.01083)
