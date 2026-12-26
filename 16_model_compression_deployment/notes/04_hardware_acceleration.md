# 16.4 · Hardware Acceleration

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_hardware_acceleration.md) · [Lecture](../lectures/04_hardware_acceleration.md) · [Notebook](../notebooks/04_hardware_acceleration.ipynb)

### 1. The Big Picture (What & Why)

**Why might a processor rated for twice as many operations per second barely improve inference?**

A processor needs data before it can do arithmetic. A workload can spend most of its time waiting for memory or moving tensors between devices. The Roofline model estimates which resource limits performance at a specified memory boundary.

**Real-world analogy.** A faster assembly line cannot produce more finished goods when supplies arrive too slowly. Carrying enough material for several units in each delivery can make better use of the same workers.

**Best used for.** Choosing an execution target, interpreting profiler counters and deciding whether to improve arithmetic throughput, memory reuse or device placement.

### 2. How It Works (Intuition & Algorithm)

1. Fix the operation, input shapes, numeric precision and memory boundary.
2. Count useful operations and estimate bytes crossing that boundary, including reads and writes.
3. Compare compute and bandwidth ceilings, then validate the predicted bottleneck with measurements.

~~~text
Host memory ---- transfer ----> Device memory
                                      |
                             tiles in local storage
                                      |
                                      v
                          parallel multiply-add units
                                      |
                              write output tiles
                                      v
                                 device memory

Host transfer time and device memory traffic are separate costs.
~~~

| Concept | How it works and what to check |
|---|---|
| **1. CPU vectorization and caches** | SIMD instructions operate on multiple values. Contiguous layouts, blocking and thread placement affect cache locality. |
| **2. GPU parallelism** | Expose enough independent operations to keep execution units busy. Coalesce adjacent memory accesses and avoid excessive synchronization. |
| **3. Matrix accelerators** | Tensor units and systolic arrays reuse operand tiles for matrix multiply–accumulate operations. Check supported dimensions, formats and accumulator precision. |
| **4. Memory hierarchy and tiling** | Reuse inputs in fast local storage before reading them again from a slower level. Include intermediate writes when estimating traffic. |
| **5. Precision and hardware support** | Compare FP32, reduced floating-point and integer paths at the actual supported shapes. Casting and padding can absorb expected gains. |
| **6. Device placement and transfers** | Include host copies, device launches and synchronization in end-to-end timing. Batch or overlap independent work when correctness permits. |

### 3. Visual / Diagram

![For a hypothetical 8 TFLOP/s processor and 200 GB/s memory path, the ceilings intersect at 40 FLOP per byte. The plotted line is an upper bound under the model.](../diagrams/04_hardware_acceleration.svg)

For a hypothetical 8 TFLOP/s processor and 200 GB/s memory path, the ceilings intersect at 40 FLOP per byte. The plotted line is an upper bound under the model.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $A,B,C$ | input matrices of shapes m by k and k by n and output of shape m by n |
| $m,k,n$ | row count, reduction length and output width |
| $s$ | bytes per stored scalar, assumed equal for the three arrays |
| $F,Q$ | floating-point operation count and bytes transferred |
| $I$ | arithmetic intensity in FLOP per byte |
| $P,\beta$ | compute ceiling in FLOP per second and bandwidth ceiling in bytes per second |
| $t,R$ | execution time in seconds and achieved throughput in FLOP per second |

For a dense matrix product starting with no cached inputs, count one fused multiply–add as two floating-point operations. Assume the two inputs are each read once and the output is written once without reading an old value.

$$
C=AB,\qquad C_{ij}=\sum_{\ell=1}^k A_{i\ell}B_{\ell j},\qquad F=2mkn,\qquad Q_{\min}=s(mk+kn+mn).\tag{1}
$$

The expression for F uses the conventional multiply–accumulate count. An explicit dot product with no initial addition has k multiplications and k minus one additions. Use one convention consistently when comparing to a processor ceiling. Actual traffic Q can exceed this ideal count due to tiling and cache misses.

$$
I=\frac{F}{Q},\qquad t\ge\max\left(\frac{F}{P},\frac{Q}{\beta}\right),\qquad R=\frac Ft\le\min(P,\beta I).\tag{2}
$$

Even with perfect overlap, execution takes at least as long as the slower resource requires. Divide F by that time to obtain the throughput bound. The crossover is $I_*=P/\beta$. Below it the bandwidth ceiling is lower. Above it the compute ceiling is lower. Other overhead can keep the achieved point well below both.

#### Worked example

Multiply **Left operand** by **Right operand**. What shape should **Matrix product** have? Calculate its first entry before continuing.

![Left operand times Right operand gives Matrix product](../diagrams/matrix/04_hardware_acceleration.svg)

$$
\begin{bmatrix}1&2&0\\-1&1&3\end{bmatrix}\quad\times\quad\begin{bmatrix}2&1\\0&2\\1&-1\end{bmatrix}=\begin{bmatrix}2&5\\1&-2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (2)(0) + (0)(1)=2$. The output has four entries, each using three multiply–accumulates. The conventional count is 24 FLOP. With four-byte scalars, reading six entries from each input and writing four outputs moves at least 64 bytes under the stated assumptions. Ideal intensity is 0.375 FLOP per byte.

#### Why can batching change the bottleneck?

Consider a projection with k inputs and n outputs per example. Its weights can serve all m rows in one batch. Divide the operation and byte counts by m.

$$
I_{\rm ideal}(m)=\frac{2kn}{s(k+n+kn/m)}.\tag{4}
$$

For one example with large k and n, the weight term dominates and intensity approaches $2/s$. As m grows, the weight traffic per example falls. Intensity approaches $2kn/[s(k+n)]$ if each input and output is transferred once. This is an optimistic bound at the chosen memory boundary.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Tile size | operand reuse per block | repeated memory reads | local storage pressure |
| Batch size | shared weight reuse | insufficient concurrency | queueing and memory pressure |
| Worker count | parallel execution | idle compute units | contention and scheduling overhead |

**Strengths**

- Counts and units allow a first comparison before renting hardware.
- Separating memory levels helps identify unnecessary transfers.

**Limitations**

- A theoretical ceiling does not predict kernel launch costs or scheduling stalls.
- The result depends on the chosen precision, shape, memory boundary and cache assumptions.

**Time and space.** A conventional dense product requires $O(mkn)$ arithmetic and $O(mk+kn+mn)$ input and output storage. A tiled implementation can use $O(b^2)$ extra fast storage per block for square tiles of side b. Estimating one Roofline point from counts costs constant time. No training is required.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compute intensity and latency bounds for a range of batch sizes, compare a tiled multiplication with a dense reference, and quantify when transfers erase a hypothetical device advantage.

**Sanity check.** Keep operation and bandwidth units consistent. Verify the small matrix example gives 24 FLOP and 64 bytes. Never interpret an analytical bound as a measured CPU or GPU time.

[Open the problem set](../notebooks/04_hardware_acceleration.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can a memory-limited operation benefit from higher arithmetic peak alone?**

<details>
<summary>Worked solution</summary>

If the byte count and bandwidth stay fixed and the operation already reaches that bandwidth ceiling, increasing compute peak cannot raise the modeled bound. Higher memory reuse can move the workload to a different point.

</details>

**Related topics.** [Model Compression](../notes/01_model_compression.md) · [Efficient Architectures](../notes/02_efficient_architectures.md) · [Inference Optimization](../notes/03_inference_optimization.md)

Further reading · [Roofline model](https://digicoll.lib.berkeley.edu/record/136692/files/EECS-2008-134.pdf) · [Data movement and GPU performance](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html) · [In-datacenter performance analysis of a TPU](https://arxiv.org/abs/1704.04760) · [MLPerf Inference](https://arxiv.org/abs/1911.02549)
