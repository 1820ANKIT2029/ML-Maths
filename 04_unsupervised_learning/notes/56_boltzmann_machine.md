# 04.7.g · Boltzmann Machine

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/56_boltzmann_machine.ipynb)

## 1. Why can updating all interacting bits at once give the wrong distribution?

Two binary switches tend to be on together. If each switch looks at the other one's old value before changing, it may miss the interaction created by the new state.

A Boltzmann machine assigns probabilities through the energy of connected binary units.

```text
   s1 ----- s2
    \       /    edges may connect units in one layer
     \     /
       s3
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $s$ | Binary vector of $m$ visible and hidden units |
| $W$ | Symmetric $m\times m$ coupling matrix with zero diagonal |
| $b$ | Bias vector |
| $Z$ | Partition function over $2^m$ states |

$$
E(s)=-b^\top s-\tfrac12 s^\top Ws,\qquad p(s)=e^{-E(s)}/Z\qquad\tag{1}
$$

Use $s=(v,h)$ when hidden units are present. $Z=\sum_s e^{-E(s)}$ normalizes all joint states. In the fully visible notebook, there is just one configuration per observed row, so no posterior over missing units is needed.

$$
\max_{W,b}\sum_i\log\sum_h p(v_i,h)\qquad\tag{2}
$$

The factor one half prevents double counting. Changing unit $j$ from zero to one adds $b_j+\sum_kW_{jk}s_k$ to negative energy. This is the conditional log odds, so the activation probability is its sigmoid. For a single free edge $w_{jk}=W_{jk}=W_{kj}$ with $j<k$, the derivative of $-E$ is $s_js_k$ because both symmetric entries change together. Differentiating $\log\sum_h e^{-E(v,h)}-\log Z$ gives

$$
\frac{\partial\log p(v)}{\partial w_{jk}}
=E_{h\mid v}[s_js_k]-E_{p(s)}[s_js_k].
$$

Each sum is normalized by its own total when differentiating its logarithm. Bias derivatives use $s_j$ in place of $s_js_k$. With all units observed, the first pair moment averaged over rows is $X^\top X/n$. Update only the off-diagonal edges.

## 3. A two-bit counterexample

Set biases to zero and the interaction to $\log 3$. States $00,01,10,11$ have unnormalized weights $1,1,1,3$. A bit is on with probability $1/2$ given a zero neighbor and $3/4$ given a one. Start at equilibrium and update both independently from the old state. Then

$$
P_{\rm parallel}(11)=\frac16\left[\frac14+2\frac12\frac34+3\left(\frac34\right)^2\right]=\frac{43}{96}.\qquad\tag{3}
$$

The required probability is $3/6=1/2$. Updating one bit from its conditional instead preserves the joint because it leaves the other marginal unchanged and restores the correct conditional. Indeed, at equilibrium the updated mass at $(a,b)$ after resampling the first bit is $\sum_c p(c,b)p(a\mid b)=p(b)p(a\mid b)=p(a,b)$. A sequence of such updates preserves equilibrium.

## 4. A worked example

![States multiplied by Couplings gives Neighbor fields.](../diagrams/56_boltzmann_machine.svg)

Find entry $(3,1)$ of **Neighbor fields**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}0&0\\1&0\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0&2\\2&0\end{bmatrix}=\begin{bmatrix}0&0\\0&2\\2&2\end{bmatrix}\qquad\tag{4}
$$

For state $(1,1)$ both fields equal 2. At zero bias the energy is $-2$ and the unnormalized weight is $e^2$. The other three states have weight 1, giving probability $e^2/(3+e^2)$ for both on.

## 5. Algorithm and assumptions

1. Specify symmetric pairwise weights.
2. Compare observed and modeled correlations.
3. Update couplings and resample one unit at a time.

**When to use it.** Tiny energy-based models and exact demonstrations of statistical learning. Weights are symmetric with no self-links and binary states use 0 and 1.

**A point to watch.** Parallel independent updates of connected units generally break the intended Gibbs transition.

## 6. Experimental design

**Preprocessing Required:** Use bounded inputs. Bernoulli likelihoods here describe binary pixels.

**Evaluation design:** Keep an independent sample for evaluation. Fit parameters on training rows only and compare the diagnostic at two training budgets. Enumerating all states here gives an exact normalizer for held-out log likelihood. The pair gap compares model moments with the training moments.

**Sanity Check:** Compare model and empirical pair moments as likelihood improves.

**Question for the experiment.** Compare the fitted and empirical moments during exact training. Why does enumeration become expensive when you add binary units?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Coupling scale | Dependence strength | Almost independent | Slow mixing |
| Step size | Moment update | Slow progress | Oscillating fit |

**Strengths (Pros):**

- General pair interactions
- Exact tiny models

**Weaknesses (Cons):**

- Exponential partition sum
- Dependent sampling

**Time & Space Complexity:** Enumerating all states costs $O(2^m m^2)$ time and $O(2^m m)$ stored states. One dense Gibbs sweep costs $O(m^2)$ time with $O(m^2)$ parameters.

</details>

## 7. Problems

1. Why does the energy contain a factor of one half?
2. Compute the probability of state 11 after one synchronous update at equilibrium and explain why sequential conditional sampling avoids this error.
3. Build the four-state transition matrix for simultaneous updates and check whether the equilibrium row vector is stationary.

<details>
<summary>Solution to problem 1</summary>

In a symmetric matrix the terms for $(i,j)$ and $(j,i)$ represent the same interaction. The factor counts it once.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/56_boltzmann_machine.ipynb) · [EM Algorithm](55_em.md) · [Helmholtz Machines](54_helmholtz_machine.md)
