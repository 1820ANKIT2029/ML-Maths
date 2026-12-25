# 15.6 · LLM Optimization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/06_optimization.md) · [Lecture](../lectures/06_optimization.md) · [Notebook](../notebooks/06_optimization.ipynb)

### 1. The Big Picture (What & Why)

**Why can reducing model size save memory yet fail to reduce latency?**

Optimization changes how a model is represented or executed. Quantization approximates values on a smaller numeric grid. Efficient attention kernels reduce data movement. Each helps only when it addresses the resource that limits the workload.

**Real-world analogy.** A smaller package takes less storage space, but unpacking it can take longer than carrying the original package across a short distance.

**Best used for.** Memory-limited inference, long prompts and high-throughput services with a measured baseline and a held-out quality budget.

### 2. How It Works (Intuition & Algorithm)

1. Profile compute, memory and transfers under a fixed workload.
2. Change one representation or execution method at a time.
3. Measure quality, peak memory, throughput and tail latency together.

~~~text
Two weight columns with unequal ranges

column 1     -0.1 --- 0 --- 0.1     fine detail
column 2     -8   --- 0 --- 8       large range

one scale       small values can round to zero
two scales      each column uses its own integer grid
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Profiling** | Separate kernel time, memory movement, communication and host overhead before changing the model. |
| **2. Arithmetic intensity** | Divide useful operations by bytes moved to reason about compute and bandwidth limits. |
| **3. Reduced precision** | Select lower floating-point formats with sufficient range and verify stable accumulation. |
| **4. Post-training quantization** | Fit weight or activation scales after training and evaluate representative held-out cases. |
| **5. Quantization-aware training** | Expose the optimizer to simulated rounding and clipping during training. |
| **6. Granularity** | Choose per-tensor, per-channel or grouped scales based on dynamic range and kernel support. |
| **7. Outlier smoothing** | SmoothQuant redistributes magnitude between activation and weight channels through compensating scales. |
| **8. Second-order quantization** | GPTQ uses calibration activations to approximate how weight rounding affects layer outputs. |
| **9. Pruning and sparsity** | Remove weights or structured groups only when accuracy and hardware support justify it. |
| **10. Distillation** | Train a smaller student to imitate teacher distributions or responses and re-evaluate independently. |
| **11. FlashAttention** | Tile exact attention and maintain online softmax summaries to reduce memory transfers. |
| **12. Kernel fusion** | Combine compatible operations to avoid repeatedly reading and writing intermediate arrays. |
| **13. KV compression** | Reduce cache precision or stored states and test quality at long positions. |
| **14. Benchmark design** | Hold workload and model versions fixed. Separate warm-up, sustained throughput, memory and tail measurements. |

### 3. Visual / Diagram

![LLM Optimization · Smaller steps preserve detail inside the chosen range. Clipped values incur extra error outside it.](../diagrams/06_optimization.svg)

Smaller steps preserve detail inside the chosen range. Clipped values incur extra error outside it.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $W$ | d by h dense weight matrix |
| $X$ | n by d activation matrix |
| $b$ | bits per quantized weight with b at least two |
| $q$ | largest positive integer magnitude |
| $D$ | diagonal matrix of h positive column scales |
| $Z$ | integer weight codes |
| $\hat W$ | reconstructed weight matrix |

$$
q=2^{b-1}-1,\quad s_j=\frac{\max_i|W_{ij}|}{q},\quad D=\operatorname{diag}(s),\qquad Z=\operatorname{clip}(\operatorname{round}(WD^{-1}),-q,q),\quad \hat W=ZD\tag{1}
$$

Divide each output column by its scale, round to the closest integer and clamp to the symmetric range. A zero column can use scale one with all codes zero. The most negative signed code is unused in this convention. With no clipping beyond endpoint rounding, each error magnitude is at most half its column scale.

$$
E=W-\hat W,\qquad \|XW-X\hat W\|_F^2=\operatorname{tr}(E^\top X^\top XE),\qquad \|XE\|_F\le\|X\|_2\|E\|_F\tag{2}
$$

The first identity expands the squared output residual. The notation $\operatorname{tr}$ sums the diagonal, the Frobenius norm sums squared entries before taking a square root, and $\|X\|_2$ is the largest singular value of X. Errors along heavily activated input directions can matter much more than weight error alone. Compare candidate scales using representative calibration rows and reserve separate examples to estimate final distortion.

#### Worked example

Multiply **Integer codes** by **Column scales**. Predict the shape of **Reconstructed weights** and work out its first entry.

![Integer codes times Column scales gives Reconstructed weights](../diagrams/matrix/06_optimization.svg)

$$
\begin{bmatrix}2&-1\\-3&2\\1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0.25&0\\0&2\end{bmatrix}=\begin{bmatrix}0.5&-2\\-0.75&4\\0.25&0\end{bmatrix}\tag{3}
$$

The first entry is $(2)(0.25) + (-1)(0)=0.5$. Code two in the first column represents 0.5, but code two in the second column represents four. Decoding the integer array without the scales loses the meaning of the layer.

#### Why might one outlier damage a whole layer?

Suppose the largest absolute value in a tensor is eight. At four bits a global scale is eight sevenths. A column whose largest magnitude is 0.1 has all entries below half that step.

$$
s_{\rm tensor}=8/7,\qquad s_{\rm small}=0.1/7,\qquad 0.1<s_{\rm tensor}/2\tag{4}
$$

The global grid rounds the small column to zero. A separate scale recovers its maximum exactly and limits other errors to about 0.00714.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Bit width | number of grid levels | large rounding error | smaller memory savings |
| Group size | weights sharing a scale | metadata overhead | outliers reduce precision elsewhere |

**Strengths**

- Reduces weight traffic when supported by suitable kernels.
- Per-channel scales protect small columns.

**Limitations**

- Packing and dequantization introduce overhead.
- Low layer error may still change a close token decision.

**Time and space.** Scale fitting and quantizing take $O(dh)$ work. Ideal packed storage is $bdh/8$ bytes plus scales and alignment. Dense multiplication still performs $O(ndh)$ arithmetic unless the algorithm changes.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare tensor-wide and per-column quantization over several bit widths. Measure activation-weighted distortion using fresh inputs and estimate packed size separately.

**Sanity check.** Verify the half-step rounding bound. The notebook stores codes in ordinary arrays for transparency, so the calculated packed size is an estimate.

[Open the problem set](../notebooks/06_optimization.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Should we select precision from weight error alone?**

<details>
<summary>Worked solution</summary>

No. Check held-out end-task quality, execution support and wall-clock behavior under the intended batch and context sizes.

</details>

**Related topics.** [LLM Architecture](../notes/01_architecture.md) · [Inference Engineering](../notes/04_inference.md) · [Serving and Deployment](../notes/05_serving.md)

Further reading · [FlashAttention](https://arxiv.org/abs/2205.14135) · [SmoothQuant](https://arxiv.org/abs/2211.10438) · [GPTQ](https://arxiv.org/abs/2210.17323)
