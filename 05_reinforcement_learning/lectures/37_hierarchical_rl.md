# 05.5c · Hierarchical RL

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/37_hierarchical_rl.md) · [Full lecture](../lectures/37_hierarchical_rl.md) · [Problem set](../notebooks/37_hierarchical_rl.ipynb)

## 1. How do we discount a choice that takes several steps?

A delivery agent can choose a complete elevator ride instead of choosing a button press every second. Its duration depends on the queue.

Hierarchical RL organizes primitive actions into reusable skills called options. Skills shorten high-level planning horizons while preserving the elapsed time of primitive actions.

![choose option → run internal policy → terminate after k steps → update high level](../diagrams/37_hierarchical_rl.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $o$ | option |
| $k$ | primitive duration |
| $\beta_o$ | termination probability |
| $R_o$ | within-option discounted reward |
| $P_o^\gamma$ | discounted transition matrix |

$$
R_o=\sum_{j=0}^{k-1}\gamma^j r_j,\quad y=R_o+\gamma^k\max_{o'}Q(s',o')\tag{1}
$$

$$
Q_o=r_o+P_o^\gamma V,\qquad (P_o^\gamma)_{ij}=E[\gamma^k\mathbf1(S_k=j)\mid S_0=i,o]\tag{2}
$$

Here $r_o$ is expected $R_o$, $V$ takes the maximum over available options and the final bootstrap is zero for true task termination. Split the primitive return at time $k$. Factoring $\gamma^k$ out of all later rewards gives the target. A sample update moves $Q(s,o)$ toward $y$ by a learning-rate fraction.

The discounted kernel has row sum $E[\gamma^k]$ when all endpoints are represented. Duration and endpoint can be dependent. Multiplying an ordinary transition matrix by one average discount can therefore misprice specific destinations.

## 3. A worked example

Find entry $(1,1)$ of **Option target** by pairing the first row of **Time weights** with the first column of **Rewards and tail**. Predict the output shape first.

![Time weights times Rewards and tail gives Option target.](../diagrams/matrix/37_hierarchical_rl.svg)

$$
\begin{bmatrix}1&1/2&1/4\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\\4\end{bmatrix}=\begin{bmatrix}3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1/2)(2) + (1/4)(4)=3$. The option lasts two primitive steps. Its internal return is 2 and continuation contributes 1. Using a single discount on the tail would give 4 instead of 3.

## 4. Why is discounting by the mean duration generally inaccurate?

If durations one and three are equally likely with discount .5, expected discount is $(.5+.125)/2=.3125$. Discounting the average duration two gives .25. For $0<\gamma<1$, the second derivative in $k$ is $(\log\gamma)^2\gamma^k>0$. Jensen's inequality therefore gives $\gamma^{E[k]}\le E[\gamma^k]$ for a finite mean duration, strictly for nonconstant durations.

### Does the option backup remain a contraction?

Assume $0\le\gamma<1$ and $k\ge1$ almost surely. With $(Tu)(s)=\max_o[r_o(s)+(P_o^\gamma u)_s]$, switching from $u$ to $v$ changes a fixed option score by at most $\sum_j(P_o^\gamma)_{sj}|u_j-v_j|\le E[\gamma^k\mid s,o]\|u-v\|_\infty$. The maximum changes by at most the largest such difference.

$$
\|Tu-Tv\|_\infty\le\max_{s,o}E[\gamma^k\mid s,o]\|u-v\|_\infty\le\gamma\|u-v\|_\infty.\tag{4}
$$

For skills lasting at least three steps the factor tightens to $\gamma^3$. Allowing a zero-duration loop removes this simple guarantee and can trigger endless high-level choices without any passage of time.

## 5. From the equations to a decision

1. Define initiation states, a skill policy and its stopping rule.
2. Execute until termination while accumulating discounted rewards.
3. Bootstrap the next option value using the actual duration.

**Conditions.** Options must terminate appropriately and admit a well-defined high-level state.

**Failure mode.** Ending a skill is different from ending the task.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Termination rate | skill duration | inflexible plans | primitive behavior |
| Option count | skill diversity | missing actions | hard exploration |

**Strengths**

- Temporal abstraction
- Skill reuse

**Weaknesses**

- Skill design
- Credit assignment across levels

**Time and space.** For $n$ states and $m$ options store $O(nm)$ high-level values. A decision scans $m$ options, then incurs $k$ primitive policy calls.

## 6. Experiment

Compare exact discounted continuation with two shortcuts across a range of discounts for random durations one and three.

<details>
<summary>Interpret the comparison</summary>

Using one step gives too much weight to the continuation of a long option. It overvalues positive continuations and undervalues negative ones. Mean duration ignores duration variability.

</details>

## 7. Problem set

1. Why is discounting by the mean duration generally inaccurate?
2. Find entry $(1,1)$ of **Option target** by pairing the first row of **Time weights** with the first column of **Rewards and tail**. Predict the output shape first.
3. Compare exact discounted continuation with two shortcuts across a range of discounts for random durations one and three.
4. Does the option backup remain a contraction? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/37_hierarchical_rl.ipynb) · [Bellman Equations (optimality & expectation)](../notes/02_bellman_equations.md) · [Goal-Conditioned RL](../notes/41_goal_conditioned_rl.md)

Further reading · [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)
