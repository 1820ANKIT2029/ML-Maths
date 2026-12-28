# 06.9d · Curriculum Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/62_curriculum_learning.md) · [Full lecture](../lectures/62_curriculum_learning.md) · [Problem set](../notebooks/62_curriculum_learning.ipynb)

**Syllabus coverage.** Curriculum Learning

## 1. Can the order of examples change what a model learns?

A beginner may learn obvious shapes before ambiguous ones. The same ordering can be harmful if the easy examples come from only one class.

Curriculum learning changes which training examples receive weight as optimization progresses.

![rank difficulty → select active set → optimize → expand coverage](../diagrams/62_curriculum_learning.svg)

## 2. Mathematical formulation

Assign each example a time-dependent weight. Normalize by the active mass and gradually let harder examples influence the update.

| Symbol | Meaning and shape |
|---|---|
| $X$ | n input rows |
| $y$ | responses |
| $D_t$ | diagonal nonnegative sample weights |
| $w$ | coefficients |
| $Z_t$ | sum of weights |
| $t$ | curriculum stage with positive total weight |

$$
L_t=\frac{(Xw-y)^\top D_t(Xw-y)}{2Z_t}\tag{1}
$$

Fix weights during one update. For residual $r=Xw-y$, differentiating the quadratic gives $X^\top(D_t+D_t^\top)r/(2Z_t)$. The two terms coincide.

$$
\nabla_w L_t=X^\top D_t(Xw-y)/Z_t\tag{2}
$$

Binary weights restrict the gradient to an active subset. Increasing its size gradually changes the objective. If example weights depend on the predictor and are differentiated, additional terms appear.

**Key assumptions.** The active weights must be nonnegative and sum to a positive value. Monitor performance on hard groups as the curriculum changes.

## 3. A worked example

Find entry $(1,1)$ of **Active residuals** by pairing the first row of **Selection** with the first column of **Residuals**. Predict the output shape first.

![Selection times Residuals gives Active residuals.](../diagrams/matrix/62_curriculum_learning.svg)

$$
\begin{bmatrix}1&0&0\\0&1&0\\0&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\\6\end{bmatrix}=\begin{bmatrix}2\\-1\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(-1) + (0)(6)=2$. With an intercept only, averaging active residuals yields .5. Including the third changes it to $7/3$. Normalization must use the active count.

## 4. Why can ordering matter with one pass of SGD?

Start at zero and take steps of size .5 on half-squared errors to targets 0 and 2. Visiting 0 then 2 gives 1. Reversing them gives .5. The latest example changes the result more.

### How concentrated are the curriculum weights?

Normalize nonnegative sample weights $d_i$ to probabilities $p_i=d_i/\sum_j d_j$. Compare the effective sample count for weights $(1,1,0,0)$ and $(1,1,1,1)$.

$$
n_{\rm eff}=\frac1{\sum_i p_i^2},\qquad n_{\rm early}=2,\quad n_{\rm late}=4.\tag{4}
$$

For independent observations with common variance $\sigma^2$, the variance of their weighted mean is $\sigma^2\sum_i p_i^2$. Equating it to the variance $\sigma^2/n_{\rm eff}$ of a uniform mean explains the formula. Multiplying all weights by the same positive factor has no effect. This diagnostic detects concentration even when the nominal dataset size stays fixed.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Expansion speed | access to difficult rows | persistent bias | little curriculum effect |

**Strength.** Can stabilize early optimization.

**Limitation.** A difficulty proxy can silently exclude a subgroup.

**Time and space.** Sorting $n$ scores takes $O(n\log n)$ and stores $O(n)$ indices. Deployment is unchanged.

## 6. Experiment

Compare uniform and easy-first regression with the same number of parameter updates. Define difficulty using training features alone.

<details>
<summary>Interpret the result</summary>

Report held-out errors throughout and compare final values. An early advantage need not persist after both see all rows.

</details>

## 7. Problem set

1. Why can ordering matter with one pass of SGD?
2. Find entry $(1,1)$ of **Active residuals** by pairing the first row of **Selection** with the first column of **Residuals**. Predict the output shape first.
3. Compare uniform and easy-first regression with the same number of parameter updates. Define difficulty using training features alone.

[Work through the calculations](../notebooks/62_curriculum_learning.ipynb) · [Early Stopping](../notes/60_early_stopping.md) · [Learning Rate Scheduling](../notes/67_learning_rate_schedules.md)

Further reading · [Research paper · arXiv 2101.10382](https://arxiv.org/abs/2101.10382)
