# 13.1d · Meta-Learning · MAML and Prototypical Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_meta_learning.md) · [Lecture](../lectures/04_meta_learning.md) · [Notebook](../notebooks/04_meta_learning.ipynb)

### 1. The Big Picture (What & Why)

**Can a model learn how to adapt to a new task?**

Meta-learning trains across tasks so that a small support set is enough to solve the next one. MAML learns a useful starting point for gradient updates. Prototypical networks learn a space in which a class average becomes a useful classifier.

**Real-world analogy.** Practice learning new card games. Use a few demonstration rounds to infer each game's rules and score yourself on fresh rounds.

**Best used for.** Families of related tasks with distinct training and evaluation tasks, such as personalization or recognizing new categories from examples.

### 2. How It Works (Intuition & Algorithm)

~~~text
Sample a training task and separate support from query
      |
      v
Adapt on support by a gradient step or by forming prototypes
      |
      v
Use query loss to improve the shared initialization or embedding
~~~

### 3. Visual / Diagram

![Meta-Learning · MAML and Prototypical Networks · A held-out task has its own support set. Its query labels are for evaluation only.](../diagrams/04_meta_learning.svg)

A held-out task has its own support set. Its query labels are for evaluation only.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $\tau$ | task sampled from a task distribution |
| $S_\tau,Q_\tau$ | disjoint support and query sets |
| $\theta,\theta'_\tau$ | d-vectors before and after adaptation |
| $L_S,L_Q$ | mean losses on the indicated sets |
| $\alpha,\beta$ | inner and outer learning rates |
| $H_S$ | support Hessian at the shared start |

$$
\theta'_\tau=\theta-\alpha\nabla L_{S_\tau}(\theta),\qquad J(\theta)=\mathbb E_\tau L_{Q_\tau}(\theta'_\tau)\tag{1}
$$

A standard training loss rewards a good prediction now. Here the objective rewards predictions after adapting. For one task the derivative of the inner update is the identity minus the step size times the support Hessian. Apply its transpose to the query gradient evaluated after adaptation.

$$
\nabla J=\mathbb E_\tau[(I_d-\alpha H_{S_\tau})^\top\nabla L_{Q_\tau}(\theta'_\tau)],\qquad \theta\leftarrow\theta-\beta\nabla J\tag{2}
$$

Estimate the expectation by averaging training episodes. First-order MAML drops the Hessian term. For a linear model with support design X and half mean squared loss, $H_S=X^\top X/|S|$. The next example isolates the chain rule for one task.

#### Worked example

Multiply **Inner Jacobian transpose** by **Query gradient**. Predict the shape of **Meta-gradient** and work out its first entry.

![Inner Jacobian transpose times Query gradient gives Meta-gradient](../diagrams/matrix/04_meta_learning.svg)

$$
\begin{bmatrix}0.8&0\\0&0.5\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}1.6\\-0.5\end{bmatrix}\tag{3}
$$

The first entry is $(0.8)(2) + (0)(-1)=1.6$. The query gradient becomes $(1.6,-0.5)^\top$. The second coordinate contracts more because its support curvature is higher.

#### How does a prototypical network adapt without gradient steps?

Let Z be the support embedding matrix with one row per example, G the one-hot support membership matrix, D the diagonal of positive class counts and z a query embedding. Compute centroids C and normalize negative squared distances across classes.

$$
C=D^{-1}G^\top Z,\qquad p(k\mid z)=\frac{\exp(-\|z-C_k\|^2)}{\sum_j\exp(-\|z-C_j\|^2)}\tag{4}
$$

Use query negative log likelihood to train the shared encoder through both the embeddings and the centroids. Each new support set creates new class representatives. The notebook isolates this step with fixed embeddings.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Inner step size | speed of adaptation | barely changes the start | can overshoot |
| Tasks per batch | gradient averaging | noisy update | expensive iteration |

**Strengths**

- Optimizes for rapid adaptation.
- Can learn a reusable distance function.

**Limitations**

- Needs representative task diversity.
- Differentiating through long updates can consume substantial memory.

**Time and space.** For B tasks, K inner steps and gradient cost G, unrolled MAML takes roughly $O(B(K+1)G)$ work including Hessian-vector products and stores K steps per task. Predicting on a new task adds K support updates before ordinary inference.

### 6. Practical Checks & Companion Notebook

**Experiment.** Learn a scalar MAML initialization on noisy regression tasks. Compare a new task before and after adaptation, then classify queries with prototypes.

**Sanity check.** Check the meta-gradient against a central difference and check that query labels never enter the support means.

[Open the problem set](../notebooks/04_meta_learning.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why not reuse support observations as queries?**

<details>
<summary>Worked solution</summary>

That would reward memorization of the adaptation examples. Disjoint queries measure within-task transfer.

</details>

**Related topics.** [Few-Shot Learning](../notes/05_few_shot.md) · [One-Shot Learning](../notes/07_one_shot.md) · [Transfer Learning](../notes/01_transfer_learning.md)

Further reading · [Finn et al. · MAML](https://proceedings.mlr.press/v70/finn17a.html) · [Snell et al. · Prototypical networks](https://arxiv.org/abs/1703.05175)
