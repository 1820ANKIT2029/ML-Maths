# 06.9j · Warm Restarts (SGDR)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/68_warm_restarts.md) · [Full lecture](../lectures/68_warm_restarts.md) · [Problem set](../notebooks/68_warm_restarts.ipynb)

### 1. The Big Picture (What & Why)

**What is restarted in a warm restart?**

An optimizer can settle into a flat region after its rate becomes small. Restarting the rate permits larger moves while keeping the learned parameters.

SGDR repeats cosine learning-rate cycles, optionally making each successive cycle longer.

### 2. How It Works (Intuition & Algorithm)

Count steps within the current cycle. Decrease the rate along a cosine, then reset the clock at the next boundary while retaining the learned weights.

~~~text
cycle counter
   |
   +--> cosine decay
   |
   +--> reset rate
   |
   +--> continue weights
~~~

### 3. Visual / Diagram

![cycle counter → cosine decay → reset rate → continue weights](../diagrams/68_warm_restarts.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $T_i$ | cycle length |
| $u$ | steps since restart |
| $\eta_l,\eta_h$ | low and high rates |
| $m$ | cycle length multiplier |
| $g_t,w_t$ | gradient and parameter vectors at global step t |

$$
\eta(u)=\eta_l+\frac{\eta_h-\eta_l}{2}(1+\cos(\pi u/T_i)),\qquad T_{i+1}=mT_i\tag{1}
$$

At the next boundary set $u$ to zero, keep the current weights and begin the next cycle. A discrete implementation with $0\le u<T_i$ approaches the floor without sampling the endpoint. Momentum handling must be specified separately.

$$
w_{t+1}=w_t-\eta(u_t)g_t\tag{2}
$$

For SGD with gradient $g_t$, the size of an otherwise identical update jumps with the rate. A checkpoint at the end of a cycle can therefore behave differently from one immediately after a restart.

**Key assumptions.** Count cycle length and elapsed time in the same units. The discrete average depends on whether the last endpoint is sampled.

#### Worked example

Find entry $(1,1)$ of **Step lengths** by pairing the first row of **Cycle rates** with the first column of **Same gradient**. Predict the output shape first.

![Cycle rates times Same gradient gives Step lengths.](../diagrams/matrix/68_warm_restarts.svg)

$$
\begin{bmatrix}1/10&0\\0&1/100\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\2\end{bmatrix}=\begin{bmatrix}1/5\\1/50\end{bmatrix}\tag{3}
$$

The first entry is $(1/10)(2) + (0)(2)=1/5$. The same scalar gradient produces a step of .2 at the high rate versus .02 at the low rate. The two rows illustrate two times.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| First cycle length | time to first restart | restarts before settling | few restarts |

**Strength.** Creates multiple low-rate checkpoints.

**Limitation.** A restart can temporarily worsen validation loss.

**Time and space.** Rate computation and scheduler state are constant per update. Saving $k$ parameter snapshots costs $O(kp)$ for $p$ parameters.

### 6. Practical Checks & Companion Notebook

**Experiment.** Implement two cycle schedules with constant and doubled lengths. Inspect the boundary indices and compare the step sequence to a single cosine.

**Sanity check.** The first step of each cycle must use the peak. The weights must carry over the boundary.

[Open the problem set](../notebooks/68_warm_restarts.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Does keeping the same peak rate keep the total optimization budget fixed?

<details>
<summary>Worked argument</summary>

Integrating one full cosine cycle gives $T_i(\eta_l+\eta_h)/2$ because the cosine integrates to zero. A longer cycle spends more total step size even with identical endpoints.

</details>

**Related topics.** [Learning Rate Scheduling](../notes/67_learning_rate_schedules.md) · [Early Stopping](../notes/60_early_stopping.md)
