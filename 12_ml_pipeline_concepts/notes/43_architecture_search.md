# 12.13b · Neural Architecture Search

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/43_architecture_search.md) · [Lecture](../lectures/43_architecture_search.md) · [Notebook](../notebooks/43_architecture_search.ipynb)

### 1. The Big Picture (What & Why)

**How can we optimize a choice between discrete operations using derivatives?**

Architecture search chooses the network structure. A differentiable relaxation temporarily mixes candidate operations. The mixture can be trained with gradients, but selecting a single operation changes the model.

### 2. How It Works (Intuition & Algorithm)

~~~text
Define compatible operations and their cost
      |
      v
Learn ordinary weights and compare architectures on separate data
      |
      v
Discretize, retrain and independently evaluate
~~~

| Method or check | How to use it |
|---|---|
| **Random architectures** | Establish a baseline under equal budgets. |
| **Reinforcement learning** | Reward a controller for sampled networks. |
| **Evolutionary search** | Mutate and select graph structures. |
| **Differentiable search** | Optimize a continuous mixture of operations. |
| **One-shot weight sharing** | Train a supernetwork and score subnetworks. |
| **Progressive search** | Expand promising small structures. |
| **Multi-fidelity NAS** | Screen architectures on cheaper proxy runs. |

### 3. Visual / Diagram

![Neural Architecture Search · Both branches need compatible output shapes. Continuous weights let both paths influence the output during search.](../diagrams/43_architecture_search.svg)

Both branches need compatible output shapes. Continuous weights let both paths influence the output during search.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $O$ | n by m matrix of fixed scalar outputs from m candidate operations |
| $\alpha$ | length m vector of architecture logits |
| $p$ | softmax mixing weights |
| $y$ | n-vector of validation targets |
| $I$ | identity matrix of order m |

$$
p_j=\frac{\exp(\alpha_j)}{\sum_l\exp(\alpha_l)},\qquad \hat y=Op,\quad L=\frac1{2n}\|Op-y\|_2^2\tag{1}
$$

For fixed outputs the derivative with respect to p is the transpose of O applied to the residual divided by n. Differentiating each normalized exponential produces the symmetric softmax Jacobian.

$$
\frac{\partial p_j}{\partial\alpha_l}=p_j(I_{jl}-p_l),\qquad \nabla_\alpha L=(\operatorname{diag}(p)-pp^\top)O^\top(Op-y)/n\tag{2}
$$

Subtract a learning rate times this gradient. This partial derivative freezes the branch weights. A full bilevel derivative also accounts for how training weights change with architecture.

#### Worked example

Multiply **Operation outputs** by **Mix weights**. Predict the shape of **Mixed predictions** and compute its top-left entry.

![Operation outputs times Mix weights gives Mixed predictions](../diagrams/matrix/43_architecture_search.svg)

$$
\begin{bmatrix}1&3\\2&0\\0&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1/4\\3/4\end{bmatrix}=\begin{bmatrix}5/2\\1/2\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/4) + (3)(3/4)=5/2$. The first prediction is 2.5. Choosing only the second operation changes it to 3. Discretization can destroy a useful averaging effect.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Softmax temperature | divide logits before softmax | near-discrete choices with tiny gradients | almost uniform weights |

**Strength.** Relaxation admits gradient-based exploration.

**Assumptions and limitations.** Shared weights may rank operations differently from separate training.

**Time and space.** Once outputs are available, the product and gradient cost $O(nm)$ time with a factored Jacobian and $O(nm)$ output storage. A discrete path evaluates only its chosen operation.

### 6. Practical Checks & Companion Notebook

**Experiment.** Optimize a two-operation relaxation with frozen outputs. Check the analytic derivative against central differences.

**Sanity check.** The gradient should sum to zero. Compare relaxed and hard validation loss before drawing conclusions.

[Open the problem set](../notebooks/43_architecture_search.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why reserve validation data for architecture updates?**

<details>
<summary>Worked solution</summary>

Weight fitting and structure choice are different levels of optimization. A final test must remain separate from both.

</details>

**Related topics.** [Hyperparameter Search Strategies](../notes/42_search_strategies.md) · [Early Stopping and Trial Pruning](../notes/45_early_stopping.md)

Further reading · [NAS](https://arxiv.org/abs/1808.05377) · [Search](https://scikit-learn.org/stable/modules/grid_search.html)
