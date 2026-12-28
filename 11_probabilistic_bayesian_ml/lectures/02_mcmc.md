# 11.1b · Markov Chain Monte Carlo · MH, Gibbs, HMC and NUTS

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_mcmc.md) · [Lecture](../lectures/02_mcmc.md) · [Notebook](../notebooks/02_mcmc.ipynb)

**Syllabus coverage.** MCMC (MH, Gibbs, HMC, NUTS)

## 1. How can we estimate a posterior mean when its normalizing integral is unavailable?

Markov chain Monte Carlo constructs a sequence of dependent draws whose equilibrium distribution is the target posterior. Imagine exploring a terrain while spending more time in high-probability regions. The choice of transition determines how efficiently the chain explores.

![Markov Chain Monte Carlo · MH, Gibbs, HMC and NUTS · A proposal may also be rejected. In that case the next recorded state repeats the previous state. Dropping repeats biases the estimate.](../diagrams/02_mcmc.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $\pi,\tilde\pi$ | normalized target and proportional density |
| $q(z\mid x)$ | proposal density from x to z |
| $P$ | transition matrix for a finite example |
| $p,M$ | momentum and positive definite mass matrix |
| $U$ | negative log unnormalized target |
| $\epsilon$ | integration step size |

$$
a(x,z)=\min\left(1,\frac{\tilde\pi(z)q(x\mid z)}{\tilde\pi(x)q(z\mid x)}\right),\qquad \pi^\top P=\pi^\top\tag{1}
$$

Metropolis–Hastings (MH) accepts with probability a, so the unknown evidence cancels. Gibbs replaces one coordinate by a draw from its conditional distribution given all others. Hamiltonian Monte Carlo (HMC) draws $p\sim\mathcal N(0,M)$ and follows the energy $H=U(x)+p^\top M^{-1}p/2$. One leapfrog step is

$$
p_{1/2}=p-\tfrac{\epsilon}{2}\nabla U(x),\quad x'=x+\epsilon M^{-1}p_{1/2},\quad p'=p_{1/2}-\tfrac{\epsilon}{2}\nabla U(x')\tag{2}
$$

After several steps HMC accepts with probability $\min(1,e^{H_{\rm old}-H_{\rm new}})$. The No-U-Turn Sampler (NUTS) builds a trajectory in both directions and selects a state with a balance-preserving rule, stopping expansion when it detects a turn or reaches a depth limit. It adapts trajectory length. Check divergences, effective sample size and split rank-normalized $\hat R$ across chains.

## 3. A worked example

Multiply **Stationary row** by **Transition**. Predict the shape of **Next distribution** and compute its top-left entry.

![Stationary row times Transition gives Next distribution](../diagrams/matrix/02_mcmc.svg)

$$
\begin{bmatrix}2/3&1/3\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4&1/4\\1/2&1/2\end{bmatrix}=\begin{bmatrix}2/3&1/3\end{bmatrix}\tag{3}
$$

The first entry is $(2/3)(3/4) + (1/3)(1/2)=2/3$. The output equals the input. Probability flow from state one to two is $2/3$ times $1/4$, equal to the reverse flow $1/3$ times $1/2$.

### Why does the MH acceptance ratio work?

Multiply the acceptance probability by the stationary density and forward proposal probability. Simplify the minimum.

$$
\pi(x)q(z\mid x)a(x,z)=\min\{\pi(x)q(z\mid x),\pi(z)q(x\mid z)\}\tag{4}
$$

The right side is unchanged after swapping x and z. This proves detailed balance for distinct states. Rejection supplies the remaining self-transition probability.

## 4. Does a high acceptance rate guarantee accurate estimates?

Tiny proposals can be almost always accepted while barely exploring. Compare effective sample sizes and trace plots for relevant quantities.

### What do correlated draws cost?

For an AR(1)-like chain with autocorrelation $\rho^k$ at lag k, the asymptotic effective sample size is $S(1-\rho)/(1+\rho)$. At 0.9 correlation, 1900 draws carry roughly 100 independent draws' information for the mean.

### From balance to a valid estimator

Sum detailed balance over the starting state. The right side becomes $\pi(z)\sum_xP(z,x)=\pi(z)$. This proves invariance. Consistency of sample averages also needs an ergodic chain and an integrable statistic. A Gibbs update preserves the joint because it keeps the marginal of the other coordinates and restores the exact conditional.

For fixed-length HMC, each kick or drift is a shear with Jacobian determinant one. Reversing the momentum reverses the symmetric leapfrog path. Composing the steps with a final momentum flip therefore gives a volume-preserving involution. Its Metropolis ratio is the joint target density ratio $e^{H_{\rm old}-H_{\rm new}}$.

For a stationary statistic of variance $v>0$ and lag correlations $\rho^k$, there are $2(S-k)$ ordered pairs at distance $k$. Thus

$$
\operatorname{Var}(\bar g)=\frac vS\left[1+2\sum_{k=1}^{S-1}(1-k/S)\rho^k\right].
$$

For $|\rho|<1$, the bracket tends to $1+2\rho/(1-\rho)$. Equate this variance to $v/S_{\rm eff}$ for the large-sample expression above.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| MH proposal scale | distance per proposal | strong autocorrelation | frequent rejection |

**Strength.** Works with targets known up to a constant.

**Assumptions and limitations.** Stationarity alone does not ensure exploration. Disconnected regions and funnels can defeat short chains.

**Time and space.** For S HMC draws with L leapfrog steps and gradient cost G, work is $O(SLG)$ with diagonal mass and $O(Sd)$ storage for d-dimensional draws.

## 6. Experiment

Implement random-walk MH, Gibbs and fixed-length HMC for a correlated Gaussian. Compare MH scales and inspect a geometric U-turn diagnostic along one leapfrog trajectory.

<details>
<summary>Worked solution</summary>

Retain rejected states. Compare moments, acceptance and lag-one correlation. Check leapfrog reversibility. The U-turn illustration omits NUTS tree construction and candidate selection.

</details>

## 7. Problem set

1. Does a high acceptance rate guarantee accurate estimates?
2. What do correlated draws cost?
3. Implement random-walk MH, Gibbs and fixed-length HMC for a correlated Gaussian. Compare MH scales and inspect a geometric U-turn diagnostic along one leapfrog trajectory.

[Open the problem set](../notebooks/02_mcmc.ipynb) · [Exact Inference and Conjugate Priors](../notes/01_conjugacy.md) · [Variational Inference · ELBO, Mean Field and Structure](../notes/03_variational_inference.md) · [Sequential Monte Carlo and Particle Filters](../notes/06_particle_filters.md)

Further reading · [Stan](https://mc-stan.org/docs/reference-manual/mcmc.html) · [NUTS](https://jmlr.org/papers/v15/hoffman14a.html)
