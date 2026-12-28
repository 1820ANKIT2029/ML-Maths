# 11.1e · Approximate Bayesian Computation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/05_abc.md) · [Lecture](../lectures/05_abc.md) · [Notebook](../notebooks/05_abc.ipynb)

### 1. The Big Picture (What & Why)

**How can we infer a parameter when we can simulate data but cannot evaluate their likelihood?**

Approximate Bayesian computation (ABC) keeps parameter draws that generate data resembling the observations. Imagine estimating a machine setting by repeatedly running a simulator and comparing a few output statistics. The comparison defines what information the algorithm preserves.

### 2. How It Works (Intuition & Algorithm)

~~~text
Draw a parameter from its prior
      |
      v
Simulate a dataset and calculate summary statistics
      |
      v
Measure discrepancy and retain close simulations
~~~

### 3. Visual / Diagram

![Approximate Bayesian Computation · For seven observed successes, a count tolerance of one accepts six, seven or eight. The broader acceptance region changes the posterior.](../diagrams/05_abc.svg)

For seven observed successes, a count tolerance of one accepts six, seven or eight. The broader acceptance region changes the posterior.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Summary residuals** by **Scale map**. Predict the shape of **Scaled residuals** and compute its top-left entry.

![Summary residuals times Scale map gives Scaled residuals](../diagrams/matrix/05_abc.svg)

$$
\begin{bmatrix}1&2\\2&0\\0&-2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1/2\end{bmatrix}=\begin{bmatrix}1&1\\2&0\\0&-1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (2)(0)=1$. With W equal to the scale map times its transpose, squared distances are two, four and one. A tolerance of 1.5 accepts the first and third simulations.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Tolerance | acceptance region | few retained draws | prior dominates |

**Strength.** Works with a black-box simulator.

**Assumptions and limitations.** High-dimensional summaries make close matches rare. Poor simulators still yield misleading answers.

**Time and space.** For M draws, simulator cost C and k dense summary dimensions, work is $O(M(C+k^2))$. Diagonal scaling reduces the distance cost to $O(k)$ per draw.

### 6. Practical Checks & Companion Notebook

**Experiment.** Simulate binomial counts and vary the acceptance tolerance. Compare the exact-match mean and acceptance rate with analytic values.

**Sanity check.** The zero-tolerance mean should approach two thirds. With all counts accepted it should approach one half.

[Open the problem set](../notebooks/05_abc.ipynb)

### 7. Interview / Exam One-Liners & Connections

**When is zero tolerance practical?**

<details>
<summary>Worked solution</summary>

For discrete sufficient summaries with positive match probability. Exact equality of continuous random summaries usually has probability zero.

</details>

**Related topics.** [Exact Inference and Conjugate Priors](../notes/01_conjugacy.md) · [Sequential Monte Carlo and Particle Filters](../notes/06_particle_filters.md)

Further reading · [ABC](https://arxiv.org/abs/1101.0955)
