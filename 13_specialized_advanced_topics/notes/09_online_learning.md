# 13.1i · Online Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/09_online_learning.md) · [Lecture](../lectures/09_online_learning.md) · [Notebook](../notebooks/09_online_learning.ipynb)

### 1. The Big Picture (What & Why)

**How do we score and update a predictor when data arrive one at a time?**

Online learning predicts before seeing each outcome, then updates using feedback. It can react to changing conditions without repeatedly fitting on the complete history.

**Real-world analogy.** Forecast tomorrow's sales, record the forecast error when sales arrive and use that error for the next forecast.

**Best used for.** Streams of features and labels with prompt feedback, bounded storage and changing demand.

### 2. How It Works (Intuition & Algorithm)

~~~text
Observe the current input and predict
      |
      v
Reveal the label and record the loss of that prediction
      |
      v
Update the weights for the next input
~~~

### 3. Visual / Diagram

![Online Learning · Updating before measuring the current prediction produces an optimistic score.](../diagrams/09_online_learning.svg)

Updating before measuring the current prediction produces an optimistic score.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Update matrix** by **Old weights**. Predict the shape of **Homogeneous term** and work out its first entry.

![Update matrix times Old weights gives Homogeneous term](../diagrams/matrix/09_online_learning.svg)

$$
\begin{bmatrix}0.75&-0.25\\-0.25&0.75\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\0\end{bmatrix}=\begin{bmatrix}1.5\\-0.5\end{bmatrix}\tag{3}
$$

The first entry is $(0.75)(2) + (-0.25)(0)=1.5$. With input (1,1), rate 0.25 and label two, add (0.5,0.5) to obtain (2,0). The prediction was already correct, so the full update vanishes.

### 5. Key Hyperparameters & Trade-offs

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

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare two fixed step sizes on a stream whose mean changes halfway through.

**Sanity check.** Use the same observations in chronological order and record every error before updating.

[Open the problem set](../notebooks/09_online_learning.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does low regret imply perfect tracking of a changing optimum?**

<details>
<summary>Worked solution</summary>

Static regret compares cumulative loss to the best single fixed decision in hindsight. The best changing sequence is a different benchmark.

</details>

**Related topics.** [Active Learning](../notes/08_active_learning.md) · [Continual Learning](../notes/10_continual_learning.md) · [Federated Learning](../notes/12_federated_learning.md)

Further reading · [Zinkevich · Online convex programming](https://www.cs.cmu.edu/~maz/publications/ICML03.pdf)
