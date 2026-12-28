# 06.9a · L1 and L2 Regularization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/59_regularization.md) · [Full lecture](../lectures/59_regularization.md) · [Problem set](../notebooks/59_regularization.ipynb)

### 1. The Big Picture (What & Why)

**Why does one penalty produce exact zeros and another usually only shrink weights?**

A model may rely on many weak features. We can penalize magnitude smoothly or ask whether each coefficient earns its place at all.

L1 adds absolute magnitudes and L2 adds squared length to a task loss. They change optimization near zero in different ways.

### 2. How It Works (Intuition & Algorithm)

Take a task-gradient step and examine what a penalty does to the remaining coefficients. Compare uniform shrinkage with a threshold that can remove a coefficient.

~~~text
task gradient
   |
   +--> tentative step
   |
   +--> penalty update
   |
   +--> new weights
~~~

### 3. Visual / Diagram

![task gradient → tentative step → penalty update → new weights](../diagrams/59_regularization.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $W$ | weight matrix |
| $G$ | task gradient |
| $U$ | unpenalized trial point |
| $\eta$ | step size |
| $\lambda$ | penalty strength |
| $Z$ | result of the proximal L1 update |

$$
U=W-\eta G,\qquad L_\mathrm{ridge}=L+\lambda\|W\|_F^2/2\tag{1}
$$

Differentiating the squared penalty gives $\lambda W$. Ordinary SGD therefore shrinks the old weights by $1-\eta\lambda$ before adding the task step. For L1 minimize $\|Z-U\|_F^2/2+\eta\lambda\sum_{ij}|Z_{ij}|$.

$$
Z_{ij}=\operatorname{sign}(U_{ij})\max(|U_{ij}|-\eta\lambda,0)\tag{2}
$$

For a scalar entry, strict convexity makes $0\in z-u+\eta\lambda\,\partial|z|$ necessary and sufficient. For a positive solution subtract the threshold. For a negative solution add it. At zero the absolute-value subgradient is the interval from −1 to 1, covering trial magnitudes up to the threshold. This is a proximal update.

**Key assumptions.** The L1 threshold is a proximal step. The equivalence between L2 regularization and simple weight decay assumes plain SGD and the same parameter set.

#### Worked example

Find entry $(1,1)$ of **Shrunk weights** by pairing the first row of **Decay matrix** with the first column of **Weights**. Predict the output shape first.

![Decay matrix times Weights gives Shrunk weights.](../diagrams/matrix/59_regularization.svg)

$$
\begin{bmatrix}9/10&0\\0&9/10\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1/5\end{bmatrix}=\begin{bmatrix}9/5\\-9/50\end{bmatrix}\tag{3}
$$

The first entry is $(9/10)(2) + (0)(-1/5)=9/5$. L2 decay leaves $(1.8,-.18)$. Applying L1 threshold .3 to the original point instead gives $(1.7,0)$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Penalty strength | shrinkage | weak regularization | underfit |

**Strength.** Can reduce unnecessary sensitivity.

**Limitation.** Shrinking every parameter indiscriminately can hurt normalization layers.

**Time and space.** Computing and applying either penalty takes linear time in parameter count and no extra inference work.

### 6. Practical Checks & Companion Notebook

**Experiment.** Plot a scalar L1 proximal step and an L2 decay step against the identity. Count exact zeros.

**Sanity check.** L1 creates a flat interval. Ordinary L2 decay with a nonzero multiplier preserves every nonzero trial value.

[Open the problem set](../notebooks/59_regularization.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why is AdamW different from adding L2 to the gradient in Adam?

<details>
<summary>Worked argument</summary>

Adaptive scaling preconditions the gradient. Including the penalty there changes the moments and scales decay coordinate by coordinate. Decoupled decay multiplies the parameter vector by one common factor separately.

</details>

**Related topics.** [Gradient Descent and Optimizers](../notes/05_optimizers.md) · [Early Stopping](../notes/60_early_stopping.md)
