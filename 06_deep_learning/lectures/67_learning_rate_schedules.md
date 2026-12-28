# 06.9i · Learning Rate Scheduling

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/67_learning_rate_schedules.md) · [Full lecture](../lectures/67_learning_rate_schedules.md) · [Problem set](../notebooks/67_learning_rate_schedules.ipynb)

**Syllabus coverage.** Learning Rate Scheduling

## 1. Why reduce the step size near a minimum?

With noisy gradients the parameters can oscillate around a good solution even after the average direction has vanished.

A schedule changes the learning rate over training. Warmup, step decay and cosine decay target different phases of optimization.

![update count → scheduled rate → gradient step → validation curve](../diagrams/67_learning_rate_schedules.svg)

## 2. Mathematical formulation

Choose the rate for the current update and examine its effect on each curvature direction. Multiply successive factors to predict the remaining error.

| Symbol | Meaning and shape |
|---|---|
| $t,T$ | update index and total steps |
| $\eta_{\max},\eta_{\min}$ | peak and floor |
| $A$ | positive definite quadratic Hessian |
| $e_t$ | error from optimum |
| $\lambda_j$ | eigenvalue of A in direction j |

$$
\eta_t=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi t/T))\tag{1}
$$

The cosine starts at the peak at $t=0$ and reaches its floor at $t=T$. The $T$ updates indexed $0$ through $T-1$ omit that endpoint. Step decay instead multiplies the rate at selected milestones. Linear warmup increases the rate initially before a decay schedule begins.

$$
e_{t+1}=(I-\eta_t A)e_t,\qquad e_T^{(j)}=e_0^{(j)}\prod_{t=0}^{T-1}(1-\eta_t\lambda_j)\tag{2}
$$

Here $\lambda_j$ is an eigenvalue and $e^{(j)}$ its error coordinate. For positive definite $A$ and deterministic descent, $0<\eta_t<2/\lambda_{\max}$ gives $|1-\eta_t\lambda_j|<1$ in every direction. A zero eigenvalue would leave its coordinate unchanged. With random gradients a smaller final rate also attenuates injected noise.

**Key assumptions.** The eigenmode product describes deterministic steps on a fixed quadratic. With stochastic gradients the noise contributes an additional term.

## 3. A worked example

Find entry $(1,1)$ of **New error** by pairing the first row of **Transition** with the first column of **Error**. Predict the output shape first.

![Transition times Error gives New error.](../diagrams/matrix/67_learning_rate_schedules.svg)

$$
\begin{bmatrix}4/5&0\\0&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}4/5\\1/5\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(1) + (0)(1)=4/5$. With curvatures 1 and 4 a rate of .2 yields factors .8 and .2. A fixed rate cannot cancel both coordinates simultaneously.

## 4. What limits the precision of constant-step noisy descent?

For scalar curvature $a$ and independent mean-zero gradient noise variance $v$, the scalar error evolves by $e_{t+1}=(1-\eta a)e_t-\eta\xi_t$. The current noise $\xi_t$ is independent of $e_t$, so stationary error variance $s$ satisfies $s=(1-\eta a)^2 s+\eta^2 v$. In the stable region it equals $\eta v/[a(2-\eta a)]$.

### Do two schedules with the same total step length agree?

Take a unit-curvature scalar quadratic and initial parameter one. Compare rates $(0.1,0.9)$ with $(0.5,0.5)$.

$$
w_2=(1-\eta_2)(1-\eta_1),\qquad w_2^{(a)}=0.09,\quad w_2^{(b)}=0.25.\tag{4}
$$

The sums agree but the products differ. Rates determine a sequence of contractions, so matching the area under the learning-rate curve does not ensure the same iterate.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Peak rate | largest step | slow initial progress | early divergence |

**Strength.** Can combine fast progress with fine adjustment.

**Limitation.** A schedule tied to epochs changes behavior when batch size changes.

**Time and space.** Scalar scheduling takes constant work per step. The optimizer and inference costs are otherwise unchanged.

## 6. Experiment

Compare three schedules using identical noise on a quadratic. Average squared error over multiple runs at every update.

<details>
<summary>Interpret the result</summary>

Report both early speed and final error. A low final rate also slows recovery if the target changes.

</details>

## 7. Problem set

1. What limits the precision of constant-step noisy descent?
2. Find entry $(1,1)$ of **New error** by pairing the first row of **Transition** with the first column of **Error**. Predict the output shape first.
3. Compare three schedules using identical noise on a quadratic. Average squared error over multiple runs at every update.

[Work through the calculations](../notebooks/67_learning_rate_schedules.ipynb) · [Gradient Descent and Optimizers](../notes/05_optimizers.md) · [Warm Restarts (SGDR)](../notes/68_warm_restarts.md)

Further reading · [Research paper · arXiv 1506.01186](https://arxiv.org/abs/1506.01186)
