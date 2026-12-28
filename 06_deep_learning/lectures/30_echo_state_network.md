# 06.3g · Echo State Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/30_echo_state_network.md) · [Full lecture](../lectures/30_echo_state_network.md) · [Problem set](../notebooks/30_echo_state_network.ipynb)

**Syllabus coverage.** Echo State Networks (ESN)

## 1. Can a recurrent model learn without changing its recurrence?

Imagine a bank of filters with different memory lengths. A downstream estimator can combine their responses to reconstruct a delayed signal.

An echo state network fixes a random recurrent reservoir and trains a readout.

![input stream → fixed reservoir → collect state rows → ridge readout](../diagrams/30_echo_state_network.svg)

## 2. Mathematical formulation

Keep the recurrent dynamics fixed, collect the states driven by training inputs and fit a regularized linear predictor on those rows.

| Symbol | Meaning and shape |
|---|---|
| $W,U$ | fixed input and recurrent matrices |
| $h_t$ | reservoir column |
| $H$ | collected state rows |
| $Y$ | target rows |
| $\lambda$ | ridge penalty |
| $B$ | fitted readout matrix |
| $x_t$ | input column at time t |

$$
h_t=\tanh(Wx_t+Uh_{t-1})\tag{1}
$$

After a warm-up period collect each state as a row. Minimize $\|HB-Y\|_F^2+\lambda\|B\|_F^2$ in the readout $B$. The derivative is $2[H^\top(HB-Y)+\lambda B]$. Set it to zero and collect the terms in $B$.

$$
(H^\top H+\lambda I)B=H^\top Y\tag{2}
$$

For $\lambda>0$ and $v\ne0$, $v^\top(H^\top H+\lambda I)v=\|Hv\|^2+\lambda\|v\|^2>0$. This gives a unique minimizer even when columns of $H$ coincide. Check the reservoir separately by driving two initial states with the same input and comparing their distance.

**Key assumptions.** The reservoir must respond to the input while forgetting irrelevant initial conditions. Select the warm-up length without using test outcomes.

## 3. A worked example

Find entry $(1,1)$ of **Predictions** by pairing the first row of **State rows** with the first column of **Readout**. Predict the output shape first.

![State rows times Readout gives Predictions.](../diagrams/matrix/30_echo_state_network.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}2\\-1\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(-1)=2$. The readout predicts 2, −1 and 1. The last example is the sum of the first two states.

## 4. What is a sufficient condition for forgetting initialization?

Tanh is one-Lipschitz, so two states under the same drive satisfy $\|\Delta h_t\|\le\|U\|_2^t\|\Delta h_0\|$. An operator norm below one suffices. Spectral radius and operator norm need not agree.

### Why regularize only the fitted readout?

Stack fixed reservoir states in $H$ and target rows in $Y$. Differentiate half the squared residual plus $\lambda\|B\|_F^2/2$.

$$
H^\top(HB-Y)+\lambda B=0,\quad (H^\top H+\lambda I)B=H^\top Y.\tag{4}
$$

For $\lambda>0$ the coefficient matrix is positive definite even with dependent reservoir columns. Only $B$ is fitted, so a penalty on the fixed reservoir would add a constant to this objective. Solve this system using training states only.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Reservoir scale | memory persistence | short memory | unstable sensitivity |

**Strength.** Only the output requires fitting.

**Limitation.** Random features may miss task-relevant dynamics.

**Time and space.** With width $h$ and $T$ steps a dense reservoir plus ridge solve takes $O(Th^2+h^3)$ and $O(Th+h^2)$ storage.

## 6. Experiment

Train a fixed reservoir to reconstruct a three-step delay. Measure errors on a separate stream for several recurrent scales.

<details>
<summary>Interpret the result</summary>

Drop initial states independently in each stream. Choose settings on validation data before drawing a final test stream.

</details>

## 7. Problem set

1. What is a sufficient condition for forgetting initialization?
2. Find entry $(1,1)$ of **Predictions** by pairing the first row of **State rows** with the first column of **Readout**. Predict the output shape first.
3. Train a fixed reservoir to reconstruct a three-step delay. Measure errors on a separate stream for several recurrent scales.

[Work through the calculations](../notebooks/30_echo_state_network.ipynb) · [Vanilla RNN](../notes/24_rnn.md) · [S4](../notes/53_s4.md)

Further reading · [Echo state network](http://www.scholarpedia.org/article/Echo_state_network)
