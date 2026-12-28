# 11.1e · Approximate Bayesian Computation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/05_abc.md) · [Lecture](../lectures/05_abc.md) · [Notebook](../notebooks/05_abc.ipynb)

**Syllabus coverage.** ABC (likelihood-free)

## 1. How can we infer a parameter when we can simulate data but cannot evaluate their likelihood?

Approximate Bayesian computation (ABC) keeps parameter draws that generate data resembling the observations. Imagine estimating a machine setting by repeatedly running a simulator and comparing a few output statistics. The comparison defines what information the algorithm preserves.

![Approximate Bayesian Computation · For seven observed successes, a count tolerance of one accepts six, seven or eight. The broader acceptance region changes the posterior.](../diagrams/05_abc.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $\theta$ | candidate parameter |
| $x,y$ | simulated and observed data |
| $S$ | k-dimensional summary function |
| $\epsilon$ | nonnegative tolerance |
| $W$ | positive definite discrepancy weights |
| $D$ | matrix of simulation minus observation summary rows |

$$
p_\epsilon(\theta\mid S(y))\propto p(\theta)\int \mathbf1[\rho(S(x),S(y))\le\epsilon]p(x\mid\theta)\,dx\tag{1}
$$

The integral is the probability that a simulation passes the test. Repeated simulation estimates it without evaluating the likelihood. Use a sum for discrete data. For comparable units define the distance using a weighted norm with symmetric positive definite $W$. If summaries have different scales, estimate scales from pilot simulations and freeze them.

$$
D_{i:}=(S(x_i)-S(y))^\top,\quad \rho_i^2=(DWD^\top)_{ii},\quad \widehat E[g]=\frac{\sum_i a_i g(\theta_i)}{\sum_i a_i},\quad a_i=\mathbf1[\rho_i\le\epsilon]\tag{2}
$$

The average estimates a posterior expectation for a function g whenever some draws survive. Compute rowwise quadratic forms without storing the full pairwise product. At small tolerances the target approaches conditioning on the summaries under regularity conditions. Insufficient summaries still discard information.

## 3. A worked example

Multiply **Summary residuals** by **Scale map**. Predict the shape of **Scaled residuals** and compute its top-left entry.

![Summary residuals times Scale map gives Scaled residuals](../diagrams/matrix/05_abc.svg)

$$
\begin{bmatrix}1&2\\2&0\\0&-2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1/2\end{bmatrix}=\begin{bmatrix}1&1\\2&0\\0&-1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (2)(0)=1$. With W equal to the scale map times its transpose, squared distances are two, four and one. A tolerance of 1.5 accepts the first and third simulations.

### What does exact matching recover for ten Bernoulli trials?

Use a uniform prior on the success probability and accept exactly seven successes. The acceptance likelihood is the binomial mass at seven.

$$
p(\theta\mid s=7)\propto\binom{10}7\theta^7(1-\theta)^3,\quad E[\theta\mid s=7]=8/12\tag{4}
$$

The count is sufficient and the posterior is Beta(8,4). This gives a check on a method designed for less tractable models.

## 4. When is zero tolerance practical?

For discrete sufficient summaries with positive match probability. Exact equality of continuous random summaries usually has probability zero.

### What if all candidates pass?

If acceptance is certain under the simulator and prior, the ABC posterior equals the prior. A finite run with no rejections alone does not imply this.

### Which law generates accepted draws?

Under independent prior proposals followed by simulation, write $A$ for acceptance and $L_\epsilon(t)=P(A\mid\theta=t)$. Then $P(\theta\in dt,A)=p(t)L_\epsilon(t)\,dt$. Dividing by $P(A)>0$ yields the ABC posterior. The two sample averages of $a_i g(\theta_i)$ and $a_i$ converge to the corresponding numerator and denominator when the first is integrable. For proposals from a different density $q$, include the factor $p(\theta_i)/q(\theta_i)$ in both sums and require proposal support throughout the target.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Tolerance | acceptance region | few retained draws | prior dominates |

**Strength.** Works with a black-box simulator.

**Assumptions and limitations.** High-dimensional summaries make close matches rare. Poor simulators still yield misleading answers.

**Time and space.** For M draws, simulator cost C and k dense summary dimensions, work is $O(M(C+k^2))$. Diagonal scaling reduces the distance cost to $O(k)$ per draw.

## 6. Experiment

Simulate binomial counts and vary the acceptance tolerance. Compare the exact-match mean and acceptance rate with analytic values.

<details>
<summary>Worked solution</summary>

The zero-tolerance mean should approach two thirds. With all counts accepted it should approach one half.

</details>

## 7. Problem set

1. When is zero tolerance practical?
2. What if all candidates pass?
3. Simulate binomial counts and vary the acceptance tolerance. Compare the exact-match mean and acceptance rate with analytic values.

[Open the problem set](../notebooks/05_abc.ipynb) · [Exact Inference and Conjugate Priors](../notes/01_conjugacy.md) · [Sequential Monte Carlo and Particle Filters](../notes/06_particle_filters.md)

Further reading · [ABC](https://arxiv.org/abs/1101.0955)
