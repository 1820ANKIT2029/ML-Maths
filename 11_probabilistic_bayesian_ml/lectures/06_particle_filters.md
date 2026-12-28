# 11.1f · Sequential Monte Carlo and Particle Filters

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/06_particle_filters.md) · [Lecture](../lectures/06_particle_filters.md) · [Notebook](../notebooks/06_particle_filters.ipynb)

**Syllabus coverage.** SMC / Particle Filters

## 1. How do we update a location estimate as a noisy sensor reports new readings?

A particle filter tracks plausible hidden states with a weighted collection of samples. Propagation moves each candidate forward, a measurement changes its weight and resampling reallocates computation toward likely regions. It can represent several plausible locations at once.

![Sequential Monte Carlo and Particle Filters · Each propagated state votes in proportion to its likelihood times its incoming weight. Estimate the mean before adding resampling noise.](../diagrams/06_particle_filters.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x_t,y_t$ | state and observation |
| $f,g$ | state transition and measurement densities |
| $N$ | number of particles |
| $w_i$ | normalized particle weights |
| $X$ | N by d matrix of particle rows |
| $m$ | weighted mean column |

$$
x_t^i\sim f(\cdot\mid x_{t-1}^i),\quad \tilde w_t^i=w_{t-1}^i g(y_t\mid x_t^i),\quad w_t^i=\tilde w_t^i/\sum_j\tilde w_t^j\tag{1}
$$

The transition proposal cancels the transition density in the importance ratio. For a different proposal q, multiply the incremental likelihood by $f/q$ at the proposed state. Normalize log weights with log-sum-exp. The empirical distribution places mass $w_i$ at the current state of particle i.

$$
m=X^\top w,\quad V=X^\top\operatorname{diag}(w)X-mm^\top,\qquad N_{\rm eff}=\frac1{\sum_i w_i^2}\tag{2}
$$

V is the covariance of the discrete approximation. If effective sample size falls below a chosen fraction of N, sample ancestor indices by weight and reset weights to $1/N$. Repeated resampling can destroy ancestry diversity. Filtering uses observations only through t. Smoothing uses future measurements as well.

## 3. A worked example

Multiply **State columns** by **Weights**. Predict the shape of **Filtered mean** and compute its top-left entry.

![State columns times Weights gives Filtered mean](../diagrams/matrix/06_particle_filters.svg)

$$
\begin{bmatrix}0&2&4\\1&1&3\end{bmatrix}\quad\times\quad\begin{bmatrix}3/5\\3/10\\1/10\end{bmatrix}=\begin{bmatrix}1\\6/5\end{bmatrix}\tag{3}
$$

The first entry is $(0)(3/5) + (2)(3/10) + (4)(1/10)=1$. The location estimate is (1,1.2). The largest weight belongs to the first state. The effective sample size is $1/0.46$, about 2.17 out of three.

### Why does systematic resampling preserve the weighted mean in expectation?

Let $N_i$ denote the number of copies of state i. A random uniform offset in equally spaced draws gives $E[N_i]=Nw_i$.

$$
E\left[\frac1N\sum_i N_i x_i\right]=\sum_i w_i x_i\tag{4}
$$

Individual resampled means vary. A threshold avoids that extra variation when the weights are already balanced.

## 4. Does resampling create new information?

No. It changes the allocation of particles. State noise or valid rejuvenation moves are needed to explore new locations.

### What if one particle gets all the mass?

Effective sample size becomes one. After resampling the displayed weights look uniform even though all particles share an ancestor.

### Why systematic resampling preserves the mean

Let $I_i$ be particle $i$'s cumulative weight interval of length $w_i$. Take $U$ uniform on $[0,1/N)$ and points $U+j/N$ for $j=0,\dots,N-1$. Each point is uniform on its own stratum $J_j$. Thus $E[N_i\mid w]=\sum_j N\,|I_i\cap J_j|=Nw_i$, even though the counts are dependent. This is conditional unbiasedness of resampling. A self-normalized importance estimate can still have finite-sample bias.

The proposal density must cover the nonzero transition-times-likelihood region. If all weights vanish, the normalization is undefined. After resampling, propagate the selected ancestors with reset weights to avoid using the previous weights twice.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Resampling threshold | minimum effective fraction | weights collapse | duplicate particles proliferate |

**Strength.** Supports nonlinear transitions and non-Gaussian posteriors.

**Assumptions and limitations.** Particles can miss rare modes. Diagnose weight concentration before resampling.

**Time and space.** With N particles, per-particle model cost C and systematic resampling, a step takes $O(N(C+d))$ work for a mean and $O(Nd)$ state. Full covariance costs $O(Nd^2)$.

## 6. Experiment

Track a scalar random walk with a bootstrap particle filter and compare its mean to the exact Kalman update using the same data.

<details>
<summary>Worked solution</summary>

Both filters start from a standard normal prior and use identical process and sensor variances. Expect Monte Carlo differences.

</details>

## 7. Problem set

1. Does resampling create new information?
2. What if one particle gets all the mass?
3. Track a scalar random walk with a bootstrap particle filter and compare its mean to the exact Kalman update using the same data.

[Open the problem set](../notebooks/06_particle_filters.ipynb) · [Markov Chain Monte Carlo · MH, Gibbs, HMC and NUTS](../notes/02_mcmc.md) · [Gaussian Process State-Space Models](../notes/20_gp_state_space.md) · [Hidden Markov Models](../notes/26_hmm.md)

Further reading · [SMC](https://www.stats.ox.ac.uk/~doucet/doucet_johansen_tutorialPF2011.pdf)
