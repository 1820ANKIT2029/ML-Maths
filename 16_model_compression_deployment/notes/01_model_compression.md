# 16.1 · Model Compression

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_model_compression.md) · [Lecture](../lectures/01_model_compression.md) · [Notebook](../notebooks/01_model_compression.ipynb)

### 1. The Big Picture (What & Why)

**How much of a trained layer can we remove before its predictions change?**

Model compression replaces a trained model with a smaller representation under a quality constraint. The right method depends on what is scarce. A low-rank layer reduces the dimensions of two matrix products, while low-precision storage reduces the bits used per weight.

**Real-world analogy.** A map maker omits minor streets to fit a pocket map. Keeping the right roads depends on whether the map is for walkers or long-distance drivers.

**Best used for.** Memory-limited devices, download-sensitive applications and dense layers with redundant directions. Keep a representative development set and a separate test set.

### 2. How It Works (Intuition & Algorithm)

1. Measure the original model's task quality, stored bytes and target-device latency.
2. Construct candidates using training or calibration data and discard those that violate deployment constraints.
3. Choose on development data, freeze the choice and evaluate once on held-out inputs.

~~~text
Dense map      X [n x d] ---- W [d x h] ----------------> Y [n x h]

Rank-r map     X [n x d] ---- A [d x r] ---- B [r x h] -> Y' [n x h]
                                  |
                             n x r features
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Pruning** | Remove small weights or whole channels. Unstructured sparsity needs suitable storage and kernels to save time. |
| **2. PTQ and QAT** | Post-training quantization maps trained weights onto a grid. Quantization-aware training simulates rounding and clipping while updating higher-precision parameters. |
| **3. Numeric formats** | FP16 and BF16 use 16 bits with different range and precision. INT8 and packed INT4 need a scaling convention and compatible arithmetic. |
| **4. Knowledge distillation (KD)** | Teach a smaller student using the teacher's distribution as well as observed labels. Keep teacher training examples separate from evaluation. |
| **5. Truncated SVD** | Retain leading singular directions in a low-rank factorization and execute the two factors in order. |
| **6. Weight sharing** | Assign weights to a small codebook. Count the cost of both the codebook and the index for every weight. |
| **7. Neural architecture search (NAS)** | Compare feasible designs under a common training budget. Use device latency measurements and validation performance to select a candidate. |

### 3. Visual / Diagram

![For singular values 6, 3, 2, 1, 0, 0 the first two account for 45 of 50 units of squared weight norm. This is a matrix property, not an accuracy estimate.](../diagrams/01_model_compression.svg)

For singular values 6, 3, 2, 1, 0, 0 the first two account for 45 of 50 units of squared weight norm. This is a matrix property, not an accuracy estimate.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n examples by d input features |
| $W$ | d by h dense weight matrix, with bias omitted |
| $Y$ | n by h output matrix |
| $U,V$ | left and right singular vectors in orthonormal columns |
| $\sigma_j,\Sigma$ | nonnegative singular values in descending order and their diagonal matrix |
| $r$ | retained rank from one to the smaller of d and h |
| $A,B$ | d by r and r by h factors |

For one linear layer, seek the rank-r approximation minimizing squared weight error. Write its thin singular value decomposition and absorb the retained singular values into the left factor.

$$
Y=XW,\qquad W=U\Sigma V^\top,\qquad W_r=\underbrace{U_r\Sigma_r}_{A}\underbrace{V_r^\top}_{B},\qquad \hat Y=(XA)B.\tag{1}
$$

The subscript r selects the first r components. Singular directions are orthogonal under the Frobenius inner product, so squared errors add. The Eckart–Young theorem establishes optimality among matrices of rank at most r for this norm.

$$
\min_{\operatorname{rank}(Z)\le r}\|W-Z\|_F^2=\|W-W_r\|_F^2=\sum_{j>r}\sigma_j^2.\tag{2}
$$

For a nonzero W, the retained energy fraction is $\sum_{j\le r}\sigma_j^2/\sum_j\sigma_j^2$. A useful rank must also reduce the number of stored scalars. Solve $r(d+h)<dh$ to obtain $r<dh/(d+h)$ at equal precision.

#### Worked example

Multiply **Left factor** by **Right factor**. What shape should **Rank-one map** have? Calculate its first entry before continuing.

![Left factor times Right factor gives Rank-one map](../diagrams/matrix/01_model_compression.svg)

$$
\begin{bmatrix}2\\1\\-1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0.5&-1\end{bmatrix}=\begin{bmatrix}2&1&-2\\1&0.5&-1\\-1&-0.5&1\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1)=2$. Every output row is proportional to the first. The six entries in the factors represent nine matrix entries. For the single input $(1,2,0)$, the intermediate coordinate is four and the output is $(4,2,-4)$. A nonlinearity between the factors can change this result. For example, ReLU preserves the positive intermediate value four here but changes a negative one.

#### Why can two equal weight errors have different effects?

Let $E=W-W_r$. Expand the squared errors over a calibration matrix X.

$$
\|Y-\hat Y\|_F^2=\|XE\|_F^2=\operatorname{tr}(E^\top X^\top XE).\tag{4}
$$

The trace sums the diagonal. If $X^\top X$ is a positive multiple of the identity, weight error and output error rank candidates the same way. Otherwise an error along a frequently active input direction can matter disproportionately. Check actual task loss after compression.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Rank | retained directions | loses important features | factor overhead removes savings |
| Bit width | size of the quantization grid | large rounding error | little memory reduction |
| Pruning fraction | weights removed | negligible reduction | important connections lost |

**Strengths**

- SVD gives an exact weight-error formula before any fine-tuning.
- Different methods can address arithmetic, storage and training constraints separately.

**Limitations**

- Factorization adds an intermediate activation and a second operation.
- A small matrix error can still flip a prediction close to a decision boundary.

**Time and space.** A dense thin SVD takes $O(dh\min(d,h))$ work. The factored layer uses $r(d+h)$ stored weights and $nr(d+h)$ multiply–accumulates for n rows, with an additional $nr$ intermediate entries if materialized. A dense layer uses $ndh$ multiply–accumulates.

### 6. Practical Checks & Companion Notebook

**Experiment.** Train a small handwritten-digit classifier, then compare low-rank, pruned, quantized and codebook representations. Select under an explicit byte budget. A second exercise distills the teacher into a low-rank student.

**Sanity check.** Check the singular-value tail against the reconstructed weight error. Estimate metadata as well as stored values. Inspect the held-out score only after selecting the representation.

[Open the problem set](../notebooks/01_model_compression.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does 90 percent sparsity imply a tenfold speedup?**

<details>
<summary>Worked solution</summary>

No. A dense runtime may multiply all stored zeros. Sparse formats also read indices and can lose parallel efficiency. Benchmark the exported representation on the intended hardware.

</details>

**Related topics.** [Efficient Architectures](../notes/02_efficient_architectures.md) · [Inference Optimization](../notes/03_inference_optimization.md) · [Hardware Acceleration](../notes/04_hardware_acceleration.md)

Further reading · [Deep Compression](https://arxiv.org/abs/1510.00149) · [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) · [Integer-only inference](https://arxiv.org/abs/1712.05877) · [MnasNet](https://arxiv.org/abs/1807.11626) · [Low-rank expansion of convolutions](https://arxiv.org/abs/1405.3866)
