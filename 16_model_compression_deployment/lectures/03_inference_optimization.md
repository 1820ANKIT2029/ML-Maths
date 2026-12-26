# 16.3 · Inference Optimization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/03_inference_optimization.md) · [Lecture](../lectures/03_inference_optimization.md) · [Notebook](../notebooks/03_inference_optimization.ipynb)

## 1. How can we remove an operation from a model without changing its predictions?

Inference optimization changes how a trained function is executed. For example, a fixed normalization after a linear layer can be absorbed into that layer's weights and bias. This eliminates a separate pass over the intermediate tensor and creates a precise test for the deployed artifact.

1. Record reference outputs, input contracts and latency distributions in evaluation mode.
2. Rewrite one eligible part of the inference graph, preserving the order of nonlinear operations.
3. Export and reload the candidate, compare predictions, then measure cold and steady-state behavior separately.

~~~text
Training graph             inference graph
X -> affine -> normalize   X -> folded affine
                   |                   |
               activation          activation
                   |                   |
               classifier          classifier
                   |                   |
                   +-- compare logits -+
~~~

![The folded path performs one affine map before the activation. This rewrite requires input-independent statistics and a compatible graph branch.](../diagrams/03_inference_optimization.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n rows by d input coordinates |
| $W,b$ | d by h weights and h-vector of biases |
| $Z,Y$ | n by h affine and normalized outputs |
| $\mu,v$ | h-vectors of frozen means and variances |
| $\gamma,\beta$ | learned h-vectors of gains and offsets |
| $\epsilon$ | positive constant inside the square root |
| $D$ | diagonal matrix of h normalization scales |
| $\mathbf1_n$ | length n vector of ones |

Write one feature first. At inference, input-independent statistics make the normalization an affine function of its argument.

$$
Z=XW+\mathbf1_n b^\top,\qquad Y_{ij}=\gamma_j\frac{Z_{ij}-\mu_j}{\sqrt{v_j+\epsilon}}+\beta_j.\tag{1}
$$

Define $a_j=\gamma_j/\sqrt{v_j+\epsilon}$ and $D=\operatorname{diag}(a)$. Multiplying on the right scales output columns. Substitute Z, distribute the product and collect all terms that are equal for every row.

$$
\begin{aligned}
Y&=(Z-\mathbf1_n\mu^\top)D+\mathbf1_n\beta^\top\\
 &=X(WD)+\mathbf1_n\big((b-\mu)^\top D+\beta^\top\big)\\
 &=XW'+\mathbf1_n(b')^\top,\qquad W'=WD,\quad b'=D(b-\mu)+\beta .
\end{aligned}\tag{2}
$$

This is a closed-form graph rewrite. There is no optimizer step. Use the precise variance and epsilon convention of the trained layer. If statistics depend on the current input, as in ordinary layer normalization, a single fixed D generally cannot reproduce the function.

## 3. A worked example

Multiply **Original weights** by **Column scales**. What shape should **Folded weights** have? Calculate its first entry before continuing.

![Original weights times Column scales gives Folded weights](../diagrams/matrix/03_inference_optimization.svg)

$$
\begin{bmatrix}2&-1\\1&3\\-2&0.5\end{bmatrix}\quad\times\quad\begin{bmatrix}0.5&0\\0&2\end{bmatrix}=\begin{bmatrix}1&-2\\0.5&6\\-1&1\end{bmatrix}\tag{3}
$$

The first entry is $(2)(0.5) + (-1)(0)=1$. With $b=(1,-1)^\top$, $\mu=(3,1)^\top$ and $\beta=(0.5,1)^\top$, the new bias is $(-0.5,-3)^\top$. For the row $(2,0,1)$, the original affine output is $(3,-2.5)$ and the normalized output is $(0.5,-6)$. The folded path gives the same result. Applying ReLU afterward gives $(0.5,0)$.

#### What should a parity test check?

For reference logits L and candidate logits $\hat L$, test an elementwise mixed tolerance before comparing final labels.

$$
|\hat L_{ij}-L_{ij}|\le a_{\rm tol}+r_{\rm tol}|L_{ij}|.\tag{4}
$$

The nonnegative absolute tolerance controls errors near zero and the relative tolerance scales with signal size. Freeze both thresholds before final evaluation. Inspect nonfinite results explicitly. If each logit error is at most $\delta$, a winner separated from the runner-up by more than $2\delta$ cannot change. Smaller margins deserve direct inspection.

## 4. Extending the model

### Proving the classification margin condition

Let class c maximize a reference logit vector z and define its gap $g=z_c-\max_{j\ne c}z_j$. If the perturbation e satisfies $\|e\|_\infty\le\delta$, then for any competing class j,

$$
(z_c+e_c)-(z_j+e_j)\ge z_c-z_j-|e_c|-|e_j|\ge g-2\delta.\tag{5}
$$

When the final quantity is positive, every competing score stays below the winner. The converse does not follow. A small gap permits a flip but does not require one. This is a bound on the observed input and tolerance, not a population guarantee.

### Extending the rewrite to a convolution

For each output filter j, let $K_j$ contain all its spatial and input-channel weights. A scalar multiplying that channel commutes with the linear convolution sum. The bias and normalization offset must still be combined.

$$
K'_j=a_jK_j,\qquad b'_j=a_j(b_j-\mu_j)+\beta_j.\tag{6}
$$

When another branch needs the original unnormalized output, changing the shared producer changes that branch too. Check every consumer. Duplicating a producer to preserve both paths may cost more than leaving the normalization in place.

### Why a shorter graph can still be slower

Suppose a batch of B requests has fixed execution overhead $t_0$ and approximately linear compute time $Bt_1$. Its throughput is

$$
Q(B)=\frac{B}{t_0+Bt_1},\qquad \frac{1}{Q(B)}=t_1+\frac{t_0}{B}.\tag{7}
$$

This describes service time only. For equally spaced arrivals at rate $\lambda$ and a scheduler that waits for a full batch, the first request waits $(B-1)/\lambda$ and the last waits zero. Average fill delay is $(B-1)/(2\lambda)$. Additional queueing, transfer and contention increase end-to-end latency. Real compute time can be nonlinear in B.

### A defensible deployment test

Keep the released input transformation and output ordering identical. Record model and runtime versions, dtype, thread count, batch size, input shapes and warm-up policy. Separate model loading and compilation from steady-state execution. Alternate the baseline and candidate order to reduce time drift. Synchronize asynchronous accelerators before stopping a timer. Report the median and a tail percentile with enough observations. If the observed difference is comparable to run-to-run variation, repeat the comparison before claiming a gain.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Maximum batch size | shared overhead and parallel work | device underuse | excess waiting or memory |
| Shape bucket count | degree of specialization | too much padding | many compiled variants |
| Parity tolerance | permitted numerical deviation | flags roundoff as a failure | hides semantic errors |

**Strengths**

- An algebraic rewrite can preserve the trained function without collecting new labels.
- A reference-versus-candidate comparison localizes numerical regressions.

**Limitations**

- A runtime may already fuse the original operations, leaving no measurable gain.
- A graph that matches for one input size may fail on another shape or branch.

**Time and space.** Folding takes $O(dh)$ work once. Both linear maps use $O(ndh)$ arithmetic per batch. The explicit normalization costs another $O(nh)$ pass and may allocate $O(nh)$ temporary storage. The folded model retains dh weights and h biases. Profiling determines the actual effect.

| Concept | How it works and what to check |
|---|---|
| **1. Profiling and baselines** | Measure preprocessing, transfer, computation and postprocessing separately using representative inputs and batch sizes. |
| **2. Evaluation mode** | Disable training-only randomness and use the exact frozen statistics and normalization convention of the reference. |
| **3. Constant folding** | Evaluate subgraphs whose inputs are fixed at export time. A shape depending on live input may need to stay dynamic. |
| **4. Normalization folding** | Absorb a fixed per-output affine transformation into a preceding linear layer or convolution. |
| **5. Operator fusion** | Combine compatible operations into one kernel to avoid intermediate writes and launches. Check numerical behavior at the chosen precision. |
| **6. Shape and layout specialization** | Use common shape buckets and compatible memory layouts. Count padding work, recompilations and layout conversions. |
| **7. Batching and scheduling** | Share fixed overhead across requests while limiting the wait incurred while a batch forms. |
| **8. Buffer and transfer management** | Reuse nonoverlapping temporary buffers, keep data near the compute device and avoid unnecessary host copies. |
| **9. Export and verification** | Preserve input order, dtype, preprocessing, label mapping and supported operators. Validate the reloaded graph on representative and boundary cases. |

## 6. Engineering case and experiment

A classifier uses an affine feature map, fixed standardization, ReLU and a trained linear head. A new export path stores the folded arrays. A correct weight transformation can still give wrong predictions if the class order is lost or a testing application repeats preprocessing. The lab uses an in-memory NumPy archive to isolate those details. It is an array round trip, not a benchmark of an external graph runtime.

**Lab.** Build a fixed feature extractor, estimate normalization statistics on training rows and train a classifier. Fold, serialize and reload its array parameters. Test logit and decision agreement before measuring CPU latency.

**Check.** Compare both paths on singleton, ordinary and extreme inputs. Retain the activation in its original position. Use paired timing rounds, warm-up and medians rather than assuming the rewritten path must win.

## 7. Problems for review

**1. What is the folded bias when the original layer has no bias?**

<details>
<summary>Worked solution</summary>

Set b to zero. The new vector is $\beta-D\mu$, so a previously bias-free layer may need a bias after folding.

</details>

**2. Can matching top labels alone certify parity?**

<details>
<summary>Worked solution</summary>

No. Confidence, ranking of other classes and thresholded decisions can change even when the winning label stays fixed.

</details>

**3. A batch takes 2 ms of fixed overhead plus 0.5 ms per item. What is throughput at batch size eight?**

<details>
<summary>Worked solution</summary>

Eight items take six milliseconds, about 1,333 items per second before queueing and data movement.

</details>

[Open the problem set](../notebooks/03_inference_optimization.ipynb) · [Model Compression](../notes/01_model_compression.md) · [Efficient Architectures](../notes/02_efficient_architectures.md) · [Hardware Acceleration](../notes/04_hardware_acceleration.md)

Further reading · [Batch normalization](https://arxiv.org/abs/1502.03167) · [ONNX Runtime graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html) · [MLPerf Inference](https://arxiv.org/abs/1911.02549)
