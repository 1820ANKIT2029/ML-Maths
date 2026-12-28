# 05.4f · MBPO

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/34_mbpo.md) · [Full lecture](../lectures/34_mbpo.md) · [Problem set](../notebooks/34_mbpo.ipynb)

### 1. The Big Picture (What & Why)

**Where should a learned simulator start and stop?**

A model predicts one step accurately near observed states. Fifty consecutive predictions can carry it into regions it has never seen.

- **What is it?** Model-based policy optimization branches short synthetic rollouts from real replay states and trains an off-policy learner on mixed data.
- **Why use it?** Short branches limit compounding model errors while adding transitions between real samples.
- **Real-world analogy.** Take short practice detours from a surveyed route.
- **Best used for.** Continuous control with learned dynamics and replay.

### 2. How It Works (Intuition & Algorithm)

1. Fit several probabilistic dynamics models to real data.
2. Sample starting states from real replay and generate short policy rollouts.
3. Mix real and synthetic transitions in off-policy updates.

### 3. Visual / Diagram

~~~text
real replay starts
   |
   +--> sample ensemble
   |
   +--> short branches
   |
   +--> mixed updates
~~~

![real replay starts → sample ensemble → short branches → mixed updates](../diagrams/34_mbpo.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $D_r,D_m$ | real and model transition distributions |
| $\rho$ | real batch fraction |
| $g$ | per-transition update vector |
| $k$ | branch length |

$$
D_{\rm mix}=\rho D_r+(1-\rho)D_m\tag{1}
$$

$$
E_{\rm mix}[g]=[E_r[g],E_m[g]]\begin{bmatrix}\rho\\1-\rho\end{bmatrix}\tag{2}
$$

Subtract the real-data update. The gap is $(1-\rho)(E_m[g]-E_r[g])$. It can include a change in state distribution as well as transition errors. To isolate model error, couple real and simulated transitions from the same state and action. While the histories agree, use the same action and couple the two outcomes with conditional mismatch probability at most $\eta$. Let $T$ be the first mismatch time, counting from 1. Then $P(T=t)=P(T\ge t)P(T=t\mid T\ge t)\le\eta$ whenever the conditioning event is possible, and otherwise $P(T=t)=0$. Summing these disjoint events for $1\le t\le k$ gives

$$
P(\text{some mismatch by }k)\le\min(1,k\eta).\tag{3}
$$

The union bound illustrates why restarting matters. It is not a bound on the entire policy improvement step.

#### Worked example

Find entry $(1,1)$ of **Mixed update** by pairing the first row of **Update columns** with the first column of **Real and synthetic**. Predict the output shape first.

![Update columns times Real and synthetic gives Mixed update.](../diagrams/matrix/34_mbpo.svg)

$$
\begin{bmatrix}2&3\\1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4\\1/4\end{bmatrix}=\begin{bmatrix}9/4\\1/2\end{bmatrix}\tag{4}
$$

The first entry is $(2)(3/4) + (3)(1/4)=9/4$. With three quarters real data the mixed vector is $(2.25,.5)^\top$. Compare this with the real vector $(2,1)^\top$.

**Key assumptions.** Hold out independent real trajectories to evaluate model predictions.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Branch length | synthetic depth | limited reuse | distribution drift |
| Real fraction | anchor to reality | model bias | little sample benefit |

**Strengths**

- Real-state anchoring
- Efficient off-policy reuse

**Weaknesses**

- Extra model training
- Synthetic distribution shift

**Time and space.** For $B$ starts, $k$ steps and one sampled model costing $C$, generation costs $O(BkC)$ and stores $O(Bk)$ transitions. The deployed actor needs no ensemble.

### 6. Practical Checks & Companion Notebook

**Experiment.** Train a small bootstrap ensemble and branch from held-out states for a diagnostic only. Compare one and multiple simulated steps against the true nonlinear transition.

**Sanity check.** This tests rollout reliability before policy learning. Keep diagnostic transitions out of both model training and policy replay.

[Open the problem set](../notebooks/34_mbpo.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Ensemble agreement can persist when all members share the same bias.

**Self-test.** How does restarting differ from merely reducing the synthetic fraction?

<details>
<summary>Worked solution</summary>

Reducing the fraction shrinks the coefficient of an existing bias. Shortening the branch changes the synthetic distribution itself by placing its start back on observed states. It can reduce accumulated error even at fixed mixture fraction.

</details>

**Related topics.** [Dyna-Q](../notes/29_dyna_q.md) · [Dreamer](../notes/33_dreamer.md)
