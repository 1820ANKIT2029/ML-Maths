# 16.1 · Model Compression

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_model_compression.md) · [Lecture](../lectures/01_model_compression.md) · [Notebook](../notebooks/01_model_compression.ipynb)

## 1. How much of a trained layer can we remove before its predictions change?

Model compression replaces a trained model with a smaller representation under a quality constraint. The right method depends on what is scarce. A low-rank layer reduces the dimensions of two matrix products, while low-precision storage reduces the bits used per weight.

1. Measure the original model's task quality, stored bytes and target-device latency.
2. Construct candidates using training or calibration data and discard those that violate deployment constraints.
3. Choose on development data, freeze the choice and evaluate once on held-out inputs.

~~~text
Dense map      X [n x d] ---- W [d x h] ----------------> Y [n x h]

Rank-r map     X [n x d] ---- A [d x r] ---- B [r x h] -> Y' [n x h]
                                  |
                             n x r features
~~~

![For singular values 6, 3, 2, 1, 0, 0 the first two account for 45 of 50 units of squared weight norm. This is a matrix property, not an accuracy estimate.](../diagrams/01_model_compression.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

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

## 4. Extending the model

### Why the singular-value tail is a lower bound

Let P project onto the column space of a candidate Z of rank at most r. Split the residual into the part perpendicular to that space and the part within it.

$$
\|W-Z\|_F^2=\|(I-P)W\|_F^2+\|PW-Z\|_F^2\ge\|W\|_F^2-\|PW\|_F^2.\tag{5}
$$

The captured energy is $\sum_j\sigma_j^2\|Pu_j\|^2$. Each coefficient lies in the unit interval, and their sum is at most r because P projects onto at most r dimensions. The weighted sum is largest when it assigns all available mass to the largest singular values. Choosing $P=U_rU_r^\top$ and $Z=PW$ attains the bound. Ties at the cutoff can make multiple choices optimal.

### What rank fits in a serialized file?

The raw count $r(d+h)$ answers a different question from the size of a file. Suppose each scalar occupies $b$ bytes and the layer budget is $B$ bytes after excluding shared preprocessing and bias. Store two arrays with a combined overhead of $H$ bytes. Assume fixed overhead over the ranks considered, no compression of the bytes and separate storage of the two factors. The singular values are already absorbed into the left factor.

$$
\begin{aligned}
S_r&=bdr+brh+H=br(d+h)+H,\\
S_r\le B&\iff r\le \frac{B-H}{b(d+h)},\\
r_{\max}&=\min\!\left(d,h,\left\lfloor\frac{B-H}{b(d+h)}\right\rfloor\right).
\end{aligned}
$$

If $r_{\max}<1$ no positive rank fits. Otherwise equation (2) shows that raising the rank from $r$ to $r+1$ decreases the optimal squared weight error by $\sigma_{r+1}^2$. The largest feasible rank therefore minimizes this error among feasible exact truncated SVDs. Rounding the factors adds error, and validation accuracy can favor a smaller rank.

**Check the budget.** With $d=64$, $h=10$ and FP32 storage, each rank costs $4(64+10)=296$ bytes. Under $B=1280$, rank four uses $1184$ bytes and leaves only $96$ bytes for metadata. If two array headers total $256$ bytes, rank four takes $1440$ bytes. Rank three takes $888+256=1144$ bytes and fits. Measure each file when overhead varies with rank. A runtime that expands the factors may have a very different memory footprint.

### Pruning, quantization and shared values

With a binary mask M, the pruned weights are $M\odot W$. Keeping the largest magnitudes minimizes squared weight error for a fixed number of unchanged entries, since removing entry $w_{ij}$ incurs cost $w_{ij}^2$. Structured pruning instead removes whole groups and must update connected layers.

For a symmetric signed b-bit grid with positive scale s and $q=2^{b-1}-1$, use

$$
Q_s(w)=s\,\operatorname{clip}(\operatorname{round}(w/s),-q,q).\tag{6}
$$

Inside the range the absolute error is at most $s/2$. Outside it, clipping can dominate. PTQ calibrates scales on an existing model. QAT applies a simulated grid in the forward pass and often uses a straight-through gradient approximation inside the unclipped interval. Rounding itself has zero derivative almost everywhere.

For N weights shared across K centers, storing FP32 centers and fixed-width indices takes $32K+N\lceil\log_2 K\rceil$ bits before alignment. With fixed assignments the squared-error minimizing center is the mean of its assigned values. Alternate nearest-center assignment with recomputation of these means.

### How a teacher transfers information

For teacher logits t and student logits z, define $p_T=\operatorname{softmax}(t/T)$ and $q_T=\operatorname{softmax}(z/T)$ at positive temperature T. A student can minimize

$$
J=(1-\alpha)\operatorname{CE}(y,q_1)+\alpha T^2\operatorname{KL}(p_T\Vert q_T),\quad
\nabla_zJ=(1-\alpha)(q_1-y)+\alpha T(q_T-p_T).\tag{7}
$$

The one-hot label y supplies direct supervision. The teacher provides relative probabilities among alternatives. The derivative of scaled logits contributes $1/T$, and the factor $T^2$ partly offsets the shrinking differences at high temperature. Choose the blend $\alpha$ in the unit interval on development data. A student can also inherit teacher mistakes.

### Choosing a design

For candidate architecture a, let $\theta_a$ be fitted on training data, $S(a)$ its serialized size and $t_{95}(a)$ its measured 95th percentile latency. Select

$$
a^*\in\arg\min_{a:\ S(a)\le B,\ t_{95}(a)\le D}\hat R_{\rm dev}(\theta_a).\tag{8}
$$

B and D are byte and time budgets. NAS can search layer widths, depths and block types. A rank sweep is a smaller design search. If no feasible candidate remains, report the conflict rather than selecting on the test set.

### Where the factor of temperature comes from

For fixed teacher $p_T$ and student logits $z$,
$$
\mathrm{KL}(p_T\Vert q_T)=
\sum_j p_{T,j}\log p_{T,j}-p_T^\top z/T+\log\sum_j e^{z_j/T}.
$$
The first term has zero student derivative. The other two give $(q_T-p_T)/T$. Multiplication by $T^2$ produces $T(q_T-p_T)$. For $k$ classes and fixed finite logits, expanding $e^{z_j/T}$ gives $q_{T,j}=1/k+(z_j-\bar z)/(kT)+O(T^{-2})$. The same holds for the teacher, so the rescaled gradient can retain a nonzero limit even as the two distributions approach uniformity.

## 5. Design choices and computational cost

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

| Concept | How it works and what to check |
|---|---|
| **1. Pruning** | Remove small weights or whole channels. Unstructured sparsity needs suitable storage and kernels to save time. |
| **2. PTQ and QAT** | Post-training quantization maps trained weights onto a grid. Quantization-aware training simulates rounding and clipping while updating higher-precision parameters. |
| **3. Numeric formats** | FP16 and BF16 use 16 bits with different range and precision. INT8 and packed INT4 need a scaling convention and compatible arithmetic. |
| **4. Knowledge distillation (KD)** | Teach a smaller student using the teacher's distribution as well as observed labels. Keep teacher training examples separate from evaluation. |
| **5. Truncated SVD** | Retain leading singular directions in a low-rank factorization and execute the two factors in order. |
| **6. Weight sharing** | Assign weights to a small codebook. Count the cost of both the codebook and the index for every weight. |
| **7. Neural architecture search (NAS)** | Compare feasible designs under a common training budget. Use device latency measurements and validation performance to select a candidate. |

## 6. Engineering case and experiment

A classifier has a 64 by 10 output projection. Rank eight needs 592 scalars, barely below 640. Rank nine needs 666, so discarding one direction actually increases raw parameter count. Four-bit codes may save more bytes, provided the target supports packed weights. This comparison excludes any preprocessing and bias shared by all candidates.

**Lab.** Train a small handwritten-digit classifier, then compare low-rank, pruned, quantized and codebook representations. Select under an explicit byte budget. A second exercise distills the teacher into a low-rank student.

**Check.** Check the singular-value tail against the reconstructed weight error. Estimate metadata as well as stored values. Inspect the held-out score only after selecting the representation.

## 7. Problems for review

1. Take a $64\times10$ projection with a 1,280-byte budget and 256 bytes of headers. Use two bytes per left-factor entry and four per right-factor entry. What is the highest feasible rank? Why might it give a larger weight error than the singular-value tail predicts?
2. For the spectrum $(6,3,2,1,0,0)$, calculate the reduction in squared error per byte for the second and third directions under equal precision. What additional information is needed to prioritize directions across layers of different shapes?
3. Design a validation protocol for two candidates with identical stored size but different inference paths. Include a timing plan and an example where fewer scalar products could still mean a longer inference time.

[Open the problem set](../notebooks/01_model_compression.ipynb) · [Efficient Architectures](../notes/02_efficient_architectures.md) · [Inference Optimization](../notes/03_inference_optimization.md) · [Hardware Acceleration](../notes/04_hardware_acceleration.md)

Further reading · [Deep Compression](https://arxiv.org/abs/1510.00149) · [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) · [Integer-only inference](https://arxiv.org/abs/1712.05877) · [MnasNet](https://arxiv.org/abs/1807.11626) · [Low-rank expansion of convolutions](https://arxiv.org/abs/1405.3866)
