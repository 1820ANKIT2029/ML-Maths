# 17.5 · Training Infrastructure

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/05_training_infrastructure.md) · [Lecture](../lectures/05_training_infrastructure.md) · [Notebook](../notebooks/05_training_infrastructure.ipynb)

### 1. The Big Picture (What & Why)

**When does distributed training produce the same update as one large batch?**

In synchronous data parallelism each worker evaluates a different part of a batch at the same parameter values. To match a pooled mean loss, each training example must contribute the intended weight. A small last batch can otherwise distort the update.

**Real-world analogy.** To calculate an overall class average, weight each classroom mean by its student count.

**Best used for.** Training workloads where independent data partitions can share model replicas and communicate gradients.

### 2. How It Works (Intuition & Algorithm)

1. Assign distinct training rows and broadcast a common snapshot.
2. Compute local gradient sums and valid counts, then reduce them across workers.
3. Apply one synchronized update and periodically save recoverable state.

~~~text
shared weights -> worker 1 (n1 examples) --+
               -> worker 2 (n2 examples) --+--> sum / total --> update
               -> worker 3 (n3 examples) --+
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Resource sizing** | Budget weights, activations, gradients, optimizer state and working buffers. |
| **2. Data parallelism** | Replicate parameters and partition examples across workers. |
| **3. Model parallelism** | Split tensors or consecutive layers when one replica cannot fit. |
| **4. Sampling** | Shard examples without unintended duplication and coordinate shuffling. |
| **5. Collective reduction** | Aggregate gradients and counts with an explicit sum or mean convention. |
| **6. Gradient accumulation** | Accumulate numerators over microbatches before stepping the optimizer. |
| **7. Mixed precision** | Use supported low-precision operations with appropriate accumulation and loss scaling. |
| **8. Checkpointing** | Persist parameters, optimizer, learning-rate schedule, random state and data position. |
| **9. Fault recovery** | Restart from a consistent completed checkpoint and verify the resumed step. |
| **10. Utilization** | Measure useful examples per second alongside communication and input stalls. |

### 3. Visual / Diagram

![A worker with one row reports gradient two. A worker with three reports six. Their correctly weighted mean is five.](../diagrams/05_training_infrastructure.svg)

A worker with one row reports gradient two. A worker with three reports six. Their correctly weighted mean is five.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X_k,y_k$ | worker k design with n_k rows and d columns and its response vector |
| $w$ | d-vector shared across workers |
| $G$ | d by K matrix of local mean gradients |
| $N$ | total valid example count |
| $p$ | K-vector of worker shares |
| $\eta$ | positive learning rate |

For half mean squared error on worker k differentiate the residual with respect to the shared weights.

$$
L_k=\frac{\|X_kw-y_k\|^2}{2n_k},\qquad g_k=X_k^\top(X_kw-y_k)/n_k\tag{1}
$$

The global mean weights each worker by its fraction of examples. Differentiate this weighted sum while holding the same w on every worker.

$$
N=\sum_kn_k,\quad p_k=n_k/N,\quad G=[g_1,\ldots,g_K],\quad w^+=w-\eta Gp\tag{2}
$$

If a worker has no valid examples, contribute zero gradient sum and zero count. Skip an entirely empty step. Batch-dependent operations or different random masks can prevent exact equality even with correct weighting.

#### Worked example

Multiply **Local gradients** by **Row shares**. What shape should **Global gradient** have? Calculate its first entry before continuing.

![Local gradients times Row shares gives Global gradient](../diagrams/matrix/05_training_infrastructure.svg)

$$
\begin{bmatrix}2&6\\-2&2\end{bmatrix}\quad\times\quad\begin{bmatrix}0.25\\0.75\end{bmatrix}=\begin{bmatrix}5\\1\end{bmatrix}\tag{3}
$$

The first entry is $(2)(0.25) + (6)(0.75)=5$. The pooled gradient is (5,1). Equal averaging gives (4,0), missing the second component entirely. From zero at learning rate 0.1 the pooled update gives (−0.5,−0.1).

#### What if the framework averages all K worker gradients?

Let $S_k$ denote the sum of losses before local normalization. Supply each worker with an appropriately scaled objective so the collective mean recovers the desired gradient.

$$
\frac1K\sum_k\nabla\left(\frac K N S_k\right)=\frac1N\sum_k\nabla S_k\tag{4}
$$

Use the global active count for that update, including accumulated microbatches. Verify the reduction convention before applying this scaling.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Global batch size | examples per step | noisy updates | memory pressure and fewer updates |
| Checkpoint interval | progress between saves | persistent write overhead | expensive recovery |

**Strengths**

- Can reduce wall time for a large batch.
- Explicit count handling makes uneven partitions correct.

**Limitations**

- Stragglers slow synchronization.
- Communication can dominate small models.

**Time and space.** For linear regression each worker uses $O(n_kd)$ compute per step and communicates a d-vector plus a count. The local simulation stores $O(Kd)$ gradient values. Inference on one row costs $O(d)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare pooled, count-weighted and equal-worker gradients on unequal shards and trace their training losses.

**Sanity check.** Pooled and count-weighted steps should agree to numerical tolerance when all workers start at identical weights.

[Open the problem set](../notebooks/05_training_infrastructure.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is gradient accumulation equivalent to multiple optimizer steps?**

<details>
<summary>Worked solution</summary>

No. Accumulation holds weights fixed while summing contributions. Taking a step changes the point at which the next gradient is evaluated.

</details>

**Related topics.** [Experiment Management](../notes/02_experiment_management.md) · [Pipeline Orchestration](../notes/04_pipeline_orchestration.md) · [Cloud and Kubernetes](../notes/11_cloud_kubernetes.md)

Further reading · [Distributed data parallelism](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) · [Training checkpoints](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
