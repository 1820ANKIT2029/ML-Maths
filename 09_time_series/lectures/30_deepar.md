# 09.4c · DeepAR

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/30_deepar.md) · [Lecture](../lectures/30_deepar.md) · [Notebook](../notebooks/30_deepar.ipynb)

**Syllabus coverage.** DeepAR

## 1. How can many related series share a forecasting model yet have different future paths?

DeepAR trains a global recurrent model to predict a conditional distribution at each step. Sampling recursively generates paths whose future uncertainty depends on earlier outcomes.

![DeepAR · Path one and Path two](../diagrams/30_deepar.svg)

Both paths use the same first observation. Different simulated values feed the next recurrent update.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $h_t$ | d recurrent state |
| $y_t$ | scalar observation |
| $x_t$ | available features |
| $W$ | 2 by d head weights |
| $b$ | two biases |
| $\mu_t,\sigma_t$ | Gaussian location and scale |

$$
h_t=f_\theta(h_{t-1},[y_{t-1};x_t]),\quad [\mu_t;a_t]=Wh_t+b,\quad \sigma_t=\log(1+e^{a_t})+\epsilon\tag{1}
$$

A small positive floor $\epsilon$ keeps the scale valid. Factor the joint predictive density into conditional steps, then take negative logs. For a Gaussian head, ignoring the constant gives

$$
L=\sum_t\left[\log\sigma_t+\frac{(y_t-\mu_t)^2}{2\sigma_t^2}\right]\tag{2}
$$

Train across series using their observed past. During forecasting feed the previous draw back into its own state. Use a suitable count likelihood for nonnegative counts and keep scale estimates limited to history.

## 3. A worked example

Multiply **Distribution head** by **Hidden state**. Predict the dimensions of **Mean and raw scale** and compute its top-left entry.

![Distribution head times Hidden state gives Mean and raw scale](../diagrams/matrix/30_deepar.svg)

$$
\begin{bmatrix}1&1/2\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}5/2\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (1/2)(1)=5/2$. With zero biases the mean is 2.5. The raw scale one becomes about 1.313 before adding the floor.

### Where does predicted uncertainty enter training?

Use a Gaussian head with mean m and log standard deviation $b=\log\sigma$. Holding m fixed, differentiate one negative log likelihood contribution with respect to b.

$$
\ell=b+\tfrac12(y-m)^2e^{-2b},\qquad \frac{\partial\ell}{\partial b}=1-\frac{(y-m)^2}{\sigma^2}\tag{4}
$$

Here $b$ is a scalar log scale, separate from the head bias. For raw output $a$, the chain rule gives $\partial\ell/\partial a=(\partial\ell/\partial b)\operatorname{sigmoid}(a)/\sigma$. A two-standard-deviation miss yields log-scale derivative minus three. Gradient descent therefore increases the predicted scale. At a perfect mean prediction the log term pushes the scale downward, so a positive floor is useful.

## 4. Why does Gaussian training penalize overly wide intervals?

Increasing scale reduces the standardized residual term but increases log scale. At fixed nonzero residual $e$, differentiating in $\sigma$ gives $(\sigma^2-e^2)/\sigma^3$. The unconstrained optimum is $\sigma=|e|$. For $|e|\le\epsilon$ the softplus head can only approach its infimum as the raw scale tends to $-\infty$.

### What if every step ignored its preceding draw?

Starting from a fixed state with independent innovations of variance $\sigma^2$, the scalar AR(1) error at horizon $h$ is $\sum_{j=0}^{h-1}\phi^j\epsilon_{T+h-j}$. Its variance is $\sigma^2\sum_{j=0}^{h-1}\phi^{2j}$, giving $(1+\phi^2)\sigma^2$ at two steps. Feeding only the mean removes the $\phi^2\sigma^2$ contribution.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Path count | simulation precision | unstable tail quantiles | slow evaluation |

**Strength.** Sampling preserves temporal dependence.

**Assumptions and limitations.** A misspecified likelihood distorts tails. Evaluate probabilistic scores on later origins.

**Time and space.** For M paths and H steps with per-step cost C, simulation takes $O(MHC)$ time and $O(MH)$ output storage.

## 6. Experiment

Roll out a scalar Gaussian recurrent head and compare Monte Carlo spread to its analytic value.

<details>
<summary>Worked solution</summary>

The first variance is the innovation variance. Further horizons include uncertainty propagated from earlier draws.

</details>

## 7. Problem set

1. Why does Gaussian training penalize overly wide intervals?
2. What if every step ignored its preceding draw?
3. Roll out a scalar Gaussian recurrent head and compare Monte Carlo spread to its analytic value.

[Open the problem set](../notebooks/30_deepar.ipynb) · [LSTM, GRU and Bidirectional RNNs](../notes/17_recurrent_forecasting.md) · [Monte Carlo Dropout Forecasting](../notes/33_mc_dropout.md)

Further reading · [DeepAR](https://arxiv.org/abs/1704.04110)
