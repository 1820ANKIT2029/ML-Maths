# 05.4f · MBPO

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/34_mbpo.md) · [Full lecture](../lectures/34_mbpo.md) · [Problem set](../notebooks/34_mbpo.ipynb)

## 1. Where should a learned simulator start and stop?

A model predicts one step accurately near observed states. Fifty consecutive predictions can carry it into regions it has never seen.

Model-based policy optimization branches short synthetic rollouts from real replay states and trains an off-policy learner on mixed data. Short branches limit compounding model errors while adding transitions between real samples.

![real replay starts → sample ensemble → short branches → mixed updates](../diagrams/34_mbpo.svg)

## 2. Mathematical formulation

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

## 3. A worked example

Find entry $(1,1)$ of **Mixed update** by pairing the first row of **Update columns** with the first column of **Real and synthetic**. Predict the output shape first.

![Update columns times Real and synthetic gives Mixed update.](../diagrams/matrix/34_mbpo.svg)

$$
\begin{bmatrix}2&3\\1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4\\1/4\end{bmatrix}=\begin{bmatrix}9/4\\1/2\end{bmatrix}\tag{4}
$$

The first entry is $(2)(3/4) + (3)(1/4)=9/4$. With three quarters real data the mixed vector is $(2.25,.5)^\top$. Compare this with the real vector $(2,1)^\top$.

## 4. How does restarting differ from merely reducing the synthetic fraction?

Reducing the fraction shrinks the coefficient of an existing bias. Shortening the branch changes the synthetic distribution itself by placing its start back on observed states. It can reduce accumulated error even at fixed mixture fraction.

### How can a model ensemble express two types of uncertainty?

Let a model index $j$ be drawn uniformly. Suppose its scalar prediction has mean $\mu_j$ and variance $s_j^2$. Subtract and add the ensemble mean inside the prediction error. The within-model residual has conditional mean zero, so the cross term vanishes.

$$
\operatorname{Var}(Y)=E_j[s_j^2]+\operatorname{Var}_j(\mu_j).\tag{5}
$$

The first term measures noise predicted by each member. The second measures disagreement. A validation curve should still compare both with actual errors, because shared extrapolation mistakes can leave disagreement small.

## 5. From the equations to a decision

1. Fit several probabilistic dynamics models to real data.
2. Sample starting states from real replay and generate short policy rollouts.
3. Mix real and synthetic transitions in off-policy updates.

**Conditions.** Hold out independent real trajectories to evaluate model predictions.

**Failure mode.** Ensemble agreement can persist when all members share the same bias.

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

## 6. Experiment

Train a small bootstrap ensemble and branch from held-out states for a diagnostic only. Compare one and multiple simulated steps against the true nonlinear transition.

<details>
<summary>Interpret the comparison</summary>

This tests rollout reliability before policy learning. Keep diagnostic transitions out of both model training and policy replay.

</details>

## 7. Problem set

1. How does restarting differ from merely reducing the synthetic fraction?
2. Find entry $(1,1)$ of **Mixed update** by pairing the first row of **Update columns** with the first column of **Real and synthetic**. Predict the output shape first.
3. Train a small bootstrap ensemble and branch from held-out states for a diagnostic only. Compare one and multiple simulated steps against the true nonlinear transition.
4. How can a model ensemble express two types of uncertainty? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/34_mbpo.ipynb) · [Dyna-Q](../notes/29_dyna_q.md) · [Dreamer](../notes/33_dreamer.md)

Further reading · [Research paper](https://arxiv.org/abs/1906.08253)
