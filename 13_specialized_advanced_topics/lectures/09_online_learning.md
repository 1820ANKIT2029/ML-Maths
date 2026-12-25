# 13.1i · Online Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/09_online_learning.md) · [Lecture](../lectures/09_online_learning.md) · [Notebook](../notebooks/09_online_learning.ipynb)

## 1. How do we score and update a predictor when data arrive one at a time?

Online learning predicts before seeing each outcome, then updates using feedback. It can react to changing conditions without repeatedly fitting on the complete history.

![Online Learning · Updating before measuring the current prediction produces an optimistic score.](../diagrams/09_online_learning.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x_t,w_t$ | d-dimensional input and weight vectors at round t |
| $y_t$ | observed response |
| $e_t$ | prediction minus response |
| $\eta$ | positive learning rate |
| $I_d$ | identity of order d |

$$
\hat y_t=x_t^\top w_t,\qquad \ell_t(w_t)=\tfrac12 e_t^2,\quad e_t=\hat y_t-y_t,\qquad \nabla\ell_t=e_tx_t\tag{1}
$$

Differentiating the squared residual gives an error times a feature vector. Subtract that gradient times the rate. Expanding the residual gives an affine matrix update.

$$
w_{t+1}=w_t-\eta e_tx_t=(I_d-\eta x_tx_t^\top)w_t+\eta y_tx_t\tag{2}
$$

Only the component along the current input changes. For a large input norm the same rate can overshoot. A normalized update divides the rate by squared input norm plus a small positive constant.

## 3. A worked example

Multiply **Update matrix** by **Old weights**. Predict the shape of **Homogeneous term** and work out its first entry.

![Update matrix times Old weights gives Homogeneous term](../diagrams/matrix/09_online_learning.svg)

$$
\begin{bmatrix}0.75&-0.25\\-0.25&0.75\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\0\end{bmatrix}=\begin{bmatrix}1.5\\-0.5\end{bmatrix}\tag{3}
$$

The first entry is $(0.75)(2) + (-0.25)(0)=1.5$. With input (1,1), rate 0.25 and label two, add (0.5,0.5) to obtain (2,0). The prediction was already correct, so the full update vanishes.

## 4. Which step sizes reduce error on the same example?

Substitute the update into the prediction for the same pair. Write the new residual as a multiple of the old one.

$$
e_t^{\rm new}=(1-\eta\|x_t\|^2)e_t,\quad 0<\eta<2/\|x_t\|^2\tag{4}
$$

For nonzero input this interval contracts a nonzero residual on that example. It gives no guarantee for the next input.

**Does low regret imply perfect tracking of a changing optimum?**

Static regret compares cumulative loss to the best single fixed decision in hindsight. The best changing sequence is a different benchmark.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Step size | reaction to feedback | slow drift tracking | noisy or divergent iterates |
| Averaging window | history in diagnostics | volatile estimates | conceals changes |

**Strengths**

- Constant memory in stream length.
- Immediate feedback can improve the next prediction.

**Limitations**

- Delayed labels require bookkeeping.
- Large updates can erase earlier patterns.

**Time and space.** A dense step takes $O(d)$ time and space using the residual form. Prediction alone takes $O(d)$ work.

## 6. Experiment

Compare two fixed step sizes on a stream whose mean changes halfway through.

Use the same observations in chronological order and record every error before updating.

## 7. Problems for review

**1. For a constant feature equal to one, what estimator is this?**

<details>
<summary>Worked solution</summary>

The recurrence is exponential smoothing. The old estimate has weight one minus eta and the new observation has weight eta.

</details>

**2. Set the rate to one with constant input. What is the next prediction?**

<details>
<summary>Worked solution</summary>

It is the most recently observed label. This reacts immediately but carries its noise into the next prediction.

</details>

[Open the problem set](../notebooks/09_online_learning.ipynb) · [Active Learning](../notes/08_active_learning.md) · [Continual Learning](../notes/10_continual_learning.md) · [Federated Learning](../notes/12_federated_learning.md)

Further reading · [Zinkevich · Online convex programming](https://www.cs.cmu.edu/~maz/publications/ICML03.pdf)
