# 13.1j · Continual Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/10_continual_learning.md) · [Lecture](../lectures/10_continual_learning.md) · [Notebook](../notebooks/10_continual_learning.ipynb)

## 1. Why does learning a second task sometimes destroy the first skill?

Continual learning trains on a sequence of tasks while trying to retain earlier skills. Updating only for the current loss can move important old parameters far from their earlier solution. Elastic weight consolidation, or EWC, penalizes changes in directions estimated to matter for the old task.

![Continual Learning · Replay revisits stored examples. EWC stores a local approximation of what mattered.](../diagrams/10_continual_learning.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Importance matrix** by **Displacement**. Predict the shape of **Penalty gradient at unit strength** and work out its first entry.

![Importance matrix times Displacement gives Penalty gradient at unit strength](../diagrams/matrix/10_continual_learning.svg)

$$
\begin{bmatrix}8&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0.5\\2\end{bmatrix}=\begin{bmatrix}4\\2\end{bmatrix}\tag{3}
$$

The first entry is $(8)(0.5) + (0)(2)=4$. The first weight moves less, yet the penalty gradient there is four compared with two in the second coordinate. Strong retention can also hinder a necessary change.

## 4. How do we summarize forgetting?

Let the lower triangular matrix R contain test accuracies, with row t for the stage and column j for the task. Compare a prior task's best earlier accuracy with its final value at stage T.

$$
F_j^{\rm drop}=\max_{j\le t<T}R_{tj}-R_{Tj},\qquad j<T\tag{4}
$$

A negative drop means the final model improves on the earlier best. For error metrics reverse the subtraction and use the earlier minimum.

**Is high current accuracy enough to show continual learning?**

No. Reassess earlier tasks using fixed held-out sets. Report both new-task performance and loss of earlier skills.

### Which expectation gives the diagonal?

For a fixed old input $x$ and $Y\mid x,w_A\sim N(x^\top w_A,1)$, the score at $w_A$ is $s=x(Y-x^\top w_A)$. Then $E[ss^\top\mid x]=xx^\top$ because the conditional residual has second moment one. Averaging the diagonal over old inputs yields column mean squares. Substituting observed residuals for this expectation can give a different empirical estimate. Differentiating the retention penalty gives $\lambda F(w-w_A)$ since $F$ is symmetric, yielding the stated system after adding the new task gradient.

## 5. Design choices and computational cost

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

## 6. Experiment

Solve two sequential regressions and vary the diagonal Fisher penalty.

The zero-penalty solution should match task B alone. Examine both test errors before judging retention.

## 7. Problems for review

**1. What if both tasks require opposite labels for identical inputs?**

<details>
<summary>Worked solution</summary>

A single deterministic predictor without task context cannot realize both labels. A movement penalty alone cannot remove that conflict.

</details>

**2. Make task B depend only on coordinates nearly absent in A. When should the trade-off improve?**

<details>
<summary>Worked solution</summary>

If A assigns little importance to those coordinates, B can change them while leaving predictions on A nearly unchanged.

</details>

[Open the problem set](../notebooks/10_continual_learning.ipynb) · [Multi-task Learning](../notes/03_multitask_learning.md) · [Online Learning](../notes/09_online_learning.md) · [Curriculum Learning](../notes/11_curriculum_learning.md)

Further reading · [Kirkpatrick et al. · Elastic weight consolidation](https://arxiv.org/abs/1612.00796)
