# 11.3f · Gaussian Process State-Space Models

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/20_gp_state_space.md) · [Lecture](../lectures/20_gp_state_space.md) · [Notebook](../notebooks/20_gp_state_space.ipynb)

**Syllabus coverage.** GP State Space Models

## 1. How can we learn unknown dynamics when we only observe noisy measurements of the state?

A GP state-space model places a distribution over a transition function. For a moving object, the sensor reports a noisy location and the law of motion must also be learned. Keeping those uncertainties separate helps multi-step prediction.

![Gaussian Process State-Space Models · The same latent function f governs successive transitions. Observations are noisy children of the states. Function uncertainty links transitions even across time.](../diagrams/20_gp_state_space.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x_t$ | latent state vector |
| $y_t$ | measurement vector |
| $f$ | GP transition function |
| $H$ | linear observation map |
| $Q,R$ | process and observation noise covariances |
| $D$ | evidence so far |
| $m_f,V_f$ | posterior transition mean and covariance |

$$
x_{t+1}=f(x_t)+w_t,\quad y_t=Hx_t+v_t,\quad w_t\sim\mathcal N(0,Q),\quad v_t\sim\mathcal N(0,R)\tag{1}
$$

Given a sampled function the model is Markov in the state. Integrating out the shared function creates dependencies between transitions. To learn f and the hidden path together, one can use inducing variables with variational inference or particle-based methods. For one-step moments let $m_f(x)$ and $V_f(x)$ condition on both D and the current state value.

$$
E[x_{t+1}\mid D]=E_x[m_f(x)],\quad P_{t+1}=Q+E_x[V_f(x)]+\operatorname{Cov}_x(m_f(x)),\quad S_y=HP_{t+1}H^\top+R\tag{2}
$$

Average over the filtered state distribution. Total covariance separates fresh process noise, remaining function uncertainty and uncertainty propagated from the state. The last expression is the next measurement covariance. Multi-step simulations should preserve posterior dependence of the sampled function.

## 3. A worked example

Multiply **Observation map** by **State covariance**. Predict the shape of **Intermediate product** and compute its top-left entry.

![Observation map times State covariance gives Intermediate product](../diagrams/matrix/20_gp_state_space.svg)

$$
\begin{bmatrix}1&1\\1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&1\end{bmatrix}=\begin{bmatrix}2&1\\2&-1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (1)(0)=2$. Right multiplication by the transpose of the observation map gives covariance rows (3,1) and (1,3). Adding independent sensor variance 0.5 raises only the diagonal to 3.5.

### How large can the mean error be for a quadratic transition?

Let $x\sim\mathcal N(m,v)$ and use deterministic $f(x)=x^2$. Expand x around its mean and average.

$$
E[x^2]=m^2+v,\qquad \operatorname{Var}(x^2)=2v^2+4m^2v\tag{4}
$$

At mean one and variance two, the plug-in prediction is one while the true predictive mean is three. Add independent process variance only to the second moment about the mean.

## 4. Why avoid evaluating the transition only at the mean state?

For a nonlinear f, the expected output can differ from the output at the expected input. It also omits uncertainty from the input distribution.

### What is gained by observing exact state pairs?

Transition learning becomes supervised GP regression on input and next-state pairs, with process noise in the likelihood.

### Why the variance contains two terms even before process noise

Assume fresh, centered process and measurement noises independent of each other, the state, past observations and the function. Conditional on $x_t,D$, the next state has covariance $V_f(x_t)+Q$. Averaging and adding the covariance of the conditional mean gives the forecast covariance.

For the scalar example, $x=m+\sqrt v Z$ with $Z$ standard normal. Then $x^2-E[x^2]=2m\sqrt v Z+v(Z^2-1)$. The cross term vanishes because $E[Z^3]=E[Z]=0$. Since $E[Z^4]=3$, the second term has variance $v^2(3-1)=2v^2$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Process variance | unexplained state changes | overconfident paths | dynamics overwhelmed |

**Strength.** Learns nonlinear dynamics with uncertainty about the map.

**Assumptions and limitations.** Process noise, sensor noise and a flexible transition can explain similar effects. Check identifiability and validate future rollouts.

**Time and space.** For N particles and m inducing points, dense predictive variances cost $O(Nm^2)$ per step after factorization for a scalar output. State storage includes particles and $O(m^2)$ GP factors.

## 6. Experiment

Use a small fitted scalar GP transition and propagate uncertain inputs for one step. Decompose output variance and compare against simulation.

<details>
<summary>Worked solution</summary>

The empirical variance should approach the sum of process, function and propagated state contributions.

</details>

## 7. Problem set

1. Why avoid evaluating the transition only at the mean state?
2. What is gained by observing exact state pairs?
3. Use a small fitted scalar GP transition and propagate uncertain inputs for one step. Decompose output variance and compare against simulation.

[Open the problem set](../notebooks/20_gp_state_space.ipynb) · [Sequential Monte Carlo and Particle Filters](../notes/06_particle_filters.md) · [Gaussian Process Regression and Kriging](../notes/15_gp_regression.md) · [Dynamic Bayesian Networks](../notes/27_dynamic_bayesian_networks.md)

Further reading · [GPSSM](https://arxiv.org/abs/1406.4905) · [SMC](https://www.stats.ox.ac.uk/~doucet/doucet_johansen_tutorialPF2011.pdf)
