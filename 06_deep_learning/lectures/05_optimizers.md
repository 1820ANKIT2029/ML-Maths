# 06.1e · Gradient Descent and Optimizers

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/05_optimizers.md) · [Full lecture](../lectures/05_optimizers.md) · [Problem set](../notebooks/05_optimizers.ipynb)

**Syllabus coverage.** Gradient Descent (Optimizers: SGD, Adam, AdaGrad, RMSProp, AdamW)

## 1. Why can an optimizer oscillate in one direction and crawl in another?

Picture a long narrow valley. A step large enough to cross its length may overshoot its steep sides.

An optimizer converts gradients into parameter changes. Adaptive methods rescale coordinates using their history.

![batch gradient → moment estimates → scale direction → update parameters](../diagrams/05_optimizers.svg)

## 2. Mathematical formulation

Estimate the slope on a minibatch. Maintain running moments, correct their initial bias and form a step for each coordinate. Apply any decoupled decay separately.

| Symbol | Meaning and shape |
|---|---|
| $w,g$ | parameter and gradient columns |
| $m,v$ | first and second moment estimates |
| $\eta,\epsilon$ | step size and stabilizer |
| $\beta_1,\beta_2$ | decay rates |
| $t$ | step index starting at one |
| $\lambda$ | decoupled weight decay coefficient |

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^{\odot2}\tag{1}
$$

SGD subtracts $\eta g_t$. AdaGrad divides by the square root of cumulative squared gradients plus a stabilizer. RMSProp replaces the cumulative sum by an exponential average. Adam adds momentum and corrects zero initialization.

$$
w_{t+1}=(1-\eta\lambda)w_t-\eta\,\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}\tag{2}
$$

Operations are coordinatewise. With $\lambda=0$ this is Adam. AdamW applies separate weight decay $\lambda$. For either moment write $a_t=\beta a_{t-1}+(1-\beta)u_t$ with $a_0=0$ and $0\le\beta<1$. Unrolling gives $a_t=(1-\beta)\sum_{j=1}^t\beta^{t-j}u_j$. If $E[u_j]=\mu$ is constant then $E[a_t]=(1-\beta^t)\mu$. Apply this separately to $u_t=g_t$ and $u_t=g_t^{\odot2}$. It makes no claim of unbiasedness for their nonlinear ratio.

**Key assumptions.** The quadratic convergence bound uses a positive definite Hessian and plain constant-step gradient descent. Adaptive updates obey different dynamics.

#### Reconstruct the optimizer from its memory

Let $\theta$ collect the parameters and let $g_t$ average sample gradients in a fresh minibatch. SGD subtracts $\eta g_t$. To adapt the scale of each coordinate, use the following alternatives for the accumulated squares, starting at zero.

$$
s_t^{\rm AdaGrad}=s_{t-1}^{\rm AdaGrad}+g_t^{\odot 2},\quad s_t^{\rm RMSProp}=\rho s_{t-1}^{\rm RMSProp}+(1-\rho)g_t^{\odot 2}.\tag{3}
$$

Both subtract $\eta g_t/(\sqrt{s_t}+\epsilon)$ elementwise in this convention. AdaGrad keeps all past squares. RMSProp discounts old ones using $0\le\rho<1$. Adam also smooths the numerator. For constant nonzero gradients AdaGrad steps decay roughly as $1/\sqrt t$, while RMSProp approaches a constant step.

## 3. A worked example

Find entry $(1,1)$ of **Gradient** by pairing the first row of **Curvature** with the first column of **Weights**. Predict the output shape first.

![Curvature times Weights gives Gradient.](../diagrams/matrix/05_optimizers.svg)

$$
\begin{bmatrix}1&0\\0&10\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}2\\10\end{bmatrix}\tag{4}
$$

The first entry is $(1)(2) + (0)(1)=2$. On a quadratic with this Hessian a step of .1 moves $(2,1)$ to $(1.8,0)$. The second coordinate reaches its minimum first.

## 4. Which fixed step sizes converge on a positive definite quadratic?

With Hessian $A$, the error evolves by $I-\eta A$. Along eigenvector $j$ the factor is $1-\eta\lambda_j$. All magnitudes are below one exactly when $0<\eta<2/\lambda_{\max}$.

### What happens on the first Adam step?

Start both moments at zero, set decay to zero for the weights, and use $g_1=(3,-4)^\top$. Bias correction cancels both initialization factors.

$$
\hat m_1=g_1,\quad \hat v_1=(9,16)^\top,\qquad w_2-w_1\approx(-\eta,\eta)^\top.\tag{5}
$$

With a negligible stabilizer, signs dominate magnitudes. Compare the SGD change $(-3\eta,4\eta)^\top$ before assuming equal learning rates mean equal movement.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Learning rate | update magnitude | slow progress | instability |

**Strength.** Diagonal adaptation is inexpensive.

**Limitation.** Adaptive methods still depend on scale and tuning.

**Time and space.** For $p$ parameters each update uses $O(p)$ work. Adam stores two extra vectors. Inference discards these states.

## 6. Experiment

Compare SGD, AdaGrad, RMSProp, Adam and AdamW on a shared two-dimensional quadratic.

<details>
<summary>Interpret the result</summary>

This controlled objective isolates update dynamics. A winner at one learning rate gives no universal ranking.

</details>

## 7. Problem set

1. Which fixed step sizes converge on a positive definite quadratic?
2. Find entry $(1,1)$ of **Gradient** by pairing the first row of **Curvature** with the first column of **Weights**. Predict the output shape first.
3. Compare SGD, AdaGrad, RMSProp, Adam and AdamW on a shared two-dimensional quadratic.

[Work through the calculations](../notebooks/05_optimizers.ipynb) · [L1 and L2 Regularization](../notes/59_regularization.md) · [Learning Rate Scheduling](../notes/67_learning_rate_schedules.md)

Further reading · [Research paper · arXiv 1711.05101](https://arxiv.org/abs/1711.05101)
