# 13.1j · Continual Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/10_continual_learning.md) · [Lecture](../lectures/10_continual_learning.md) · [Notebook](../notebooks/10_continual_learning.ipynb)

### 1. The Big Picture (What & Why)

**Why does learning a second task sometimes destroy the first skill?**

Continual learning trains on a sequence of tasks while trying to retain earlier skills. Updating only for the current loss can move important old parameters far from their earlier solution. Elastic weight consolidation, or EWC, penalizes changes in directions estimated to matter for the old task.

**Real-world analogy.** While learning a new piano piece, spend extra practice on finger movements shared with the older pieces you want to retain.

**Best used for.** Sequential tasks, limited storage for past data and periodic evaluation on both old and new tasks.

### 2. How It Works (Intuition & Algorithm)

~~~text
Fit task A and estimate parameter importance
      |
      v
Optimize task B with a penalty for moving important weights
      |
      v
Evaluate each learned task after each stage
~~~

### 3. Visual / Diagram

![Continual Learning · Replay revisits stored examples. EWC stores a local approximation of what mattered.](../diagrams/10_continual_learning.svg)

Replay revisits stored examples. EWC stores a local approximation of what mattered.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $w,w_A$ | current and saved d-dimensional parameters |
| $F$ | nonnegative diagonal importance matrix |
| $\lambda$ | positive retention strength |
| $X,y$ | n by d design and n responses for task B |
| $L_B$ | mean task B loss |

$$
J(w)=L_B(w)+\frac\lambda2(w-w_A)^\top F(w-w_A)\tag{1}
$$

In EWC, diagonal Fisher information measures the expected squared derivative of log likelihood per coordinate at the saved parameters. A local quadratic penalty uses this curvature to discourage damaging moves. For half mean squared error, differentiate both terms and equate their sum to zero.

$$
(X^\top X/n+\lambda F)\hat w=X^\top y/n+\lambda Fw_A\tag{2}
$$

Solve when the combined matrix is positive definite. For a unit-variance Gaussian linear model, the diagonal of the expected Fisher averaged over old training inputs equals their column mean squares. A diagonal approximation loses cross-coordinate information.

#### Worked example

Multiply **Importance matrix** by **Displacement**. Predict the shape of **Penalty gradient at unit strength** and work out its first entry.

![Importance matrix times Displacement gives Penalty gradient at unit strength](../diagrams/matrix/10_continual_learning.svg)

$$
\begin{bmatrix}8&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0.5\\2\end{bmatrix}=\begin{bmatrix}4\\2\end{bmatrix}\tag{3}
$$

The first entry is $(8)(0.5) + (0)(2)=4$. The first weight moves less, yet the penalty gradient there is four compared with two in the second coordinate. Strong retention can also hinder a necessary change.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Retention strength | old-task protection | forgets earlier tasks | blocks new learning |
| Replay capacity | stored historical examples | poor coverage | expensive storage and replay |

**Strengths**

- Diagonal protection stores few statistics.
- A retention curve exposes the adaptation cost.

**Limitations**

- Importance estimates can become stale.
- Conflicting tasks may require extra capacity or task identifiers.

**Time and space.** For the iterative version, diagonal protection adds $O(d)$ storage and work per gradient step and leaves inference unchanged. A dense linear model predicts in $O(d)$ time.

### 6. Practical Checks & Companion Notebook

**Experiment.** Solve two sequential regressions and vary the diagonal Fisher penalty.

**Sanity check.** The zero-penalty solution should match task B alone. Examine both test errors before judging retention.

[Open the problem set](../notebooks/10_continual_learning.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is high current accuracy enough to show continual learning?**

<details>
<summary>Worked solution</summary>

No. Reassess earlier tasks using fixed held-out sets. Report both new-task performance and loss of earlier skills.

</details>

**Related topics.** [Multi-task Learning](../notes/03_multitask_learning.md) · [Online Learning](../notes/09_online_learning.md) · [Curriculum Learning](../notes/11_curriculum_learning.md)

Further reading · [Kirkpatrick et al. · Elastic weight consolidation](https://arxiv.org/abs/1612.00796)
