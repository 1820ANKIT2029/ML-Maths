# 12.13a · Hyperparameter Search Strategies

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/42_search_strategies.md) · [Lecture](../lectures/42_search_strategies.md) · [Notebook](../notebooks/42_search_strategies.ipynb)

### 1. The Big Picture (What & Why)

**Why might ten random trials beat a much larger grid?**

A grid spends evaluations on every combination. If only a few coordinates matter, a random design usually explores more distinct values along those coordinates. The sampling distribution determines which regions receive attention.

### 2. How It Works (Intuition & Algorithm)

~~~text
Set ranges, scales and resource limits
      |
      v
Propose settings and measure validation loss
      |
      v
Choose the best feasible setting and refit
~~~

| Method or check | How to use it |
|---|---|
| **Grid** | Enumerate a Cartesian product. |
| **Random** | Draw independent proposals. |
| **Latin hypercube** | Stratify each marginal range. |
| **Sobol sequence** | Spread low-discrepancy points through a box. |
| **Gaussian-process optimization** | Use a surrogate and acquisition function. |
| **TPE** | Compare densities of promising and other settings. |
| **Differential evolution** | Use scaled differences between population members. |
| **CMA-ES** | Adapt the covariance of a Gaussian search distribution. |
| **Particle swarm** | Move toward personal and shared best regions. |
| **Successive halving** | Allocate increasing resources to survivors. |
| **Hyperband** | Vary the starting budget across halving brackets. |
| **ASHA** | Promote asynchronously at resource milestones. |
| **Population-based training** | Copy strong checkpoints and perturb settings. |
| **Coordinate search** | Vary one axis at a time around the current point. |

### 3. Visual / Diagram

![Hyperparameter Search Strategies · A useful region with ten percent probability mass is easier to hit than one with two percent. Both curves assume independent proposals.](../diagrams/42_search_strategies.svg)

A useful region with ten percent probability mass is easier to hit than one with two percent. Both curves assume independent proposals.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $U$ | m by d independent uniform draws on the unit interval |
| $a,b$ | positive lower and upper d-vectors for each setting |
| $H$ | m by d matrix of trial settings |
| $q$ | probability mass of the useful region |
| $m$ | number of independent trials |

$$
\log H=\mathbf1(\log a)^\top+U\operatorname{diag}(\log b-\log a)\tag{1}
$$

Take logs and exponentials elementwise. A uniform step on this scale multiplies a setting by a constant factor. For independent draws the probability of missing a fixed region every time is the product of m miss probabilities.

$$
\Pr(\mathrm{hit})=1-(1-q)^m,\qquad m\ge\left\lceil\frac{\log\delta}{\log(1-q)}\right\rceil\tag{2}
$$

The budget bound gives failure probability at most $\delta$ for $0<q,\delta<1$. It concerns coverage of a fixed region. Noisy validation can still misrank the trials.

#### Worked example

Multiply **Uniform draws** by **Log base ten widths**. Predict the shape of **Log offsets** and compute its top-left entry.

![Uniform draws times Log base ten widths gives Log offsets](../diagrams/matrix/42_search_strategies.svg)

$$
\begin{bmatrix}0&1\\1/2&1/2\\1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}4&0\\0&2\end{bmatrix}=\begin{bmatrix}0&2\\2&1\\4&0\end{bmatrix}\tag{3}
$$

The first entry is $(0)(4) + (1)(0)=0$. With lower exponents $(-3,-1)$, the middle trial has exponents $(-1,0)$ and settings $(0.1,1)$. Endpoints illustrate the limits.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Trials | coverage | misses useful scales | larger cost and validation optimism |

**Strength.** Random search has a simple coverage calculation.

**Assumptions and limitations.** Adaptive or dependent proposals invalidate the independent-trial formula.

**Time and space.** Generating settings uses $O(md)$ work and storage. K-fold scoring adds $mK$ fits.

### 6. Practical Checks & Companion Notebook

**Experiment.** Simulate hit rates and search for a regularization setting on a log scale.

**Sanity check.** Compare empirical success fractions with the independent-trial curve.

[Open the problem set](../notebooks/42_search_strategies.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why sample a learning rate on a log scale?**

<details>
<summary>Worked solution</summary>

A tenfold change is often more informative than a fixed additive step. Every decade receives equal mass within the chosen range.

</details>

**Related topics.** [Automated Pipeline Selection](../notes/41_automl.md) · [Tuning Frameworks and Trial Records](../notes/44_tuning_frameworks.md) · [Early Stopping and Trial Pruning](../notes/45_early_stopping.md)

Further reading · [Search](https://scikit-learn.org/stable/modules/grid_search.html) · [Tuning](https://jmlr.org/papers/v13/bergstra12a.html) · [Hyperband](https://jmlr.org/papers/v18/16-558.html)
