# Module 16 · Revision guide

[All four lessons and problem sets](README.md)

## Notation

| Symbol or unit | Meaning |
|---|---|
| $X\in\mathbb R^{n\times d}$ | Input batch with n rows and d features |
| $W\in\mathbb R^{d\times h}$ | Projection to h output features |
| $W^\top,\operatorname{diag}(v)$ | Transpose and a diagonal matrix containing vector v |
| $\|W\|_F^2$ | Sum of squared entries, also the sum of squared singular values |
| $\operatorname{tr}(A)$ | Sum of the diagonal entries of square matrix A |
| $\odot$ | Elementwise multiplication of equal-shaped arrays |
| $r,\sigma_j$ | Retained rank and the jth largest singular value |
| MAC | One multiply–accumulate, counted here as two floating-point operations for floating-point kernels |
| FLOP, FLOP/s | Floating-point operation count and operations per second |
| KiB, MiB | $2^{10}$ and $2^{20}$ bytes |
| GB/s, TFLOP/s | $10^9$ bytes per second and $10^{12}$ floating-point operations per second |
| p50, p95 | The median and 95th percentile of a distribution such as request latency |

### What is being optimized?

For an input x with target y drawn from a deployment population, let $f_a$ be the model using design a. Its expected loss is $R(a)=\mathbb E[\ell(f_a(x),y)]$. The empirical mean on a development set D estimates that loss. Choose among candidates with a common evaluation protocol.

$$
\hat R_D(a)=\frac1{|D|}\sum_{(x,y)\in D}\ell(f_a(x),y),\qquad
a^*\in\arg\min_a\hat R_D(a)
\quad\text{subject to}\quad
S(a)\le B,\ M(a)\le M_{\max},\ t_{95}(a)\le D_{\max}.
$$

Here S is serialized bytes, M is peak working memory and $t_{95}$ is measured tail latency. B, $M_{\max}$ and $D_{\max}$ are the corresponding budgets. Fit learned transformations and the teacher on training data. Calibrate with representative non-test data, select on development examples and reserve a final independent test. For a purely algebraic rewrite also compare the exact same inputs before and after the rewrite.

## Worked deployment decision

A device must run a classifier with a 512 by 256 dense projection. Its weight payload must fit in 160 KiB. Assume the bias and preprocessing are identical across candidates and budgeted separately. The input batch initially contains one example.

### 1. Count the weights

There are $512\cdot256=131{,}072$ entries. A dense FP32 projection needs 512 KiB. The rank-r alternative is cheaper in scalar count only when

$$
r<\frac{512\cdot256}{512+256}=170.67\ldots
$$

The storage budget imposes a tighter condition. For FP32 factors the largest feasible integer rank is $\lfloor160\cdot1024/(4\cdot768)\rfloor=53$.

| Candidate | Weight payload | MACs per input | Fits 160 KiB? |
|---|---:|---:|---|
| Dense FP32 | 512 KiB | 131,072 | No |
| Dense FP16 | 256 KiB | 131,072 | No |
| Dense INT8 with one FP32 scale per output | 129 KiB | 131,072 | Yes |
| Rank 48 with FP32 factors | 144 KiB | 36,864 | Yes |
| Rank 64 with FP32 factors | 192 KiB | 49,152 | No |

The INT8 total includes 128 KiB of codes and 1 KiB of scales, assuming symmetric encoding and no alignment padding. Rank 48 uses two products per input. Its intermediate contains 48 entries, and the runtime may allocate extra workspace. File size and peak memory answer different questions.

### 2. Check what pruning would save

Suppose a sparse format stores a four-byte floating-point value and a four-byte column index per retained entry. A 512-row compressed sparse row matrix also stores 513 four-byte row pointers. For z retained entries,

$$
S_{\rm sparse}=8z+4(513),\qquad
z\le\left\lfloor\frac{160\cdot1024-2052}{8}\right\rfloor=20{,}223.
$$

Only about 15.4 percent of original entries may remain. A dense tensor with zeroed entries would still occupy 512 KiB. Different index widths or structured formats change this calculation.

### 3. Distinguish a rewrite from an approximation

~~~text
Original     X  ->  dense  ->  frozen normalization  ->  activation
Equivalent   X  ->  folded dense                     ->  activation
Approximate  X  ->  rank-48 factors                  ->  activation
~~~

For a fixed per-channel scale D, folding changes $W$ to $WD$. If normalization and compression are both planned, decide which operator the approximation is meant to preserve. Truncating the SVD of W and then applying D may be worse than directly approximating $WD$.

For example take $W=\operatorname{diag}(3,2)$ and $D=\operatorname{diag}(1,3)$. The largest singular direction of W is the first. After folding, $WD=\operatorname{diag}(3,6)$, whose largest direction is the second. Compressing W first gives a folded rank-one approximation with error norm six. Folding first and then truncating gives error norm three. This comparison assumes Frobenius weight error. Recheck task performance under actual inputs.

### 4. Decide which candidate can meet a deadline

Suppose a development run on the target device produces the following **illustrative** measurements. The loss budget allows a drop of at most 0.5 percentage points from 94.0 percent accuracy. The p95 latency deadline is 8 ms.

| Candidate | Accuracy | p95 latency | Decision |
|---|---:|---:|---|
| Dense INT8 | 93.8% | 9.2 ms | Misses latency target |
| Rank 48 | 93.6% | 7.4 ms | Passes both development gates |

Under these assumptions rank 48 is the candidate for final assessment. The numbers are a reasoning exercise. A real decision also needs peak-memory evidence, timing uncertainty and the held-out quality check.

## Diagnostic map

| Observation | Check first |
|---|---|
| A model has many zeros but its file is unchanged | [Whether values are stored densely and how much index metadata costs](notes/01_model_compression.md) |
| An efficient block has fewer MACs and worse accuracy | [How many independent spatial directions each channel needs](notes/02_efficient_architectures.md) |
| Predictions drift after export | [Frozen statistics, scale orientation, bias correction and label order](notes/03_inference_optimization.md) |
| A faster accelerator makes little difference | [Arithmetic intensity, transfers, tiling and the unaccelerated fraction](notes/04_hardware_acceleration.md) |

## Closed-book checks

1. A matrix has singular values 4, 3 and 1. What fraction of squared norm does rank two retain?
2. A depthwise-separable block uses a 3 by 3 kernel and 32 output channels. What is its MAC ratio to the dense alternative at multiplier one?
3. If every logit changes by at most 0.03, which classification margin guarantees a unique winner stays unchanged?
4. A device has 12 TFLOP/s arithmetic peak and 300 GB/s bandwidth. What is the crossover intensity and the throughput ceiling at 8 FLOP per byte?

<details>
<summary>Worked answers</summary>

1. $(16+9)/(16+9+1)=25/26$, about 96.15 percent.
2. $1/32+1/9\approx0.1424$, about 14.24 percent of the dense MAC count.
3. A margin strictly greater than 0.06 suffices. The winning logit may fall by 0.03 while the runner-up rises by 0.03.
4. $12\cdot10^{12}/(300\cdot10^9)=40$ FLOP per byte. At intensity eight the lower ceiling is $300\cdot10^9\cdot8=2.4$ TFLOP/s.

</details>
