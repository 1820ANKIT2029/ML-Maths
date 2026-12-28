# 05.4d · AlphaZero / MuZero

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/32_alphazero_muzero.md) · [Full lecture](../lectures/32_alphazero_muzero.md) · [Problem set](../notebooks/32_alphazero_muzero.ipynb)

## 1. What must a planner know to search beyond the next action?

A two-step puzzle has deterministic rules. One planner can call those rules directly. A second has only learned predictions about useful successor states.

AlphaZero searches with known rules. MuZero searches through learned latent transitions, predicted rewards and value estimates. A prior directs limited simulations while a value head avoids rolling out every branch to the end.

![policy prior → tree simulations → visit distribution → policy and value fit](../diagrams/32_alphazero_muzero.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $h,g,f$ | representation, dynamics and prediction maps |
| $z$ | latent state |
| $p,v$ | policy and value outputs |
| $N_a$ | root visit counts |
| $\tau$ | visit temperature |

$$
z_0=h(o),\quad (\hat r,z')=g(z,a),\quad (p,v)=f(z')\tag{1}
$$

$$
\pi_a=\frac{N_a^{1/\tau}}{\sum_bN_b^{1/\tau}},\qquad L=-\pi^\top\log p+(v-y)^2+(\hat r-r)^2\tag{2}
$$

The first equation describes MuZero. The outputs at $z'$ use the search and value targets for that successor, while $\hat r$ predicts the incoming reward. For the visit policy take $\tau>0$ and at least one visit. At zero temperature use a most-visited action with an explicit tie rule. A simplified scalar loss compares prediction with search policy $\pi$, value target $y$ and observed reward $r$ at matched steps. AlphaZero omits learned reward and dynamics. For two-player games use consistent signs when backing up the opponent's value.

A common search score adds a prior-weighted bonus to action value $Q_a$.

$$
U_a=Q_a+c\,p_a\frac{\sqrt{\sum_b N_b}}{1+N_a}.\tag{3}
$$

Here $c$ controls exploration and $p$ is the prior at the node being searched. At a fixed parent count, more child visits reduce the bonus. The lab uses $\sqrt{1+\sum_bN_b}$ in the numerator so the prior already matters on the first simulation. After search, a softmax head trained by cross entropy has logit gradient $p-\pi$, moving the policy toward the visit distribution. A biased search can supply a worse policy target.

## 3. A worked example

Find entry $(1,1)$ of **Mean root score** by pairing the first row of **Visit proportions** with the first column of **Child values**. Predict the output shape first.

![Visit proportions times Child values gives Mean root score.](../diagrams/matrix/32_alphazero_muzero.svg)

$$
\begin{bmatrix}3/4&1/4\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1/5\end{bmatrix}=\begin{bmatrix}7/10\end{bmatrix}\tag{4}
$$

The first entry is $(3/4)(1) + (1/4)(-1/5)=7/10$. Three visits out of four favor the first move. With values already in the root perspective their weighted mean is .7. This average differs from the highest child value.

## 4. Can two observations share a latent state without sharing pixels?

Yes, when every relevant action sequence has the same rewards, future decision opportunities and optimal values. If their optimal actions differ, a shared deterministic prediction head cannot represent both policies correctly.

### How does a search tree produce a supervised target?

Take visit counts $(3,1)$ with unit temperature and a policy head predicting $(.2,.8)$. Write $u$ for the logits. Since $\sum_a\pi_a=1$, cross entropy equals $-\pi^\top u+\log\sum_b e^{u_b}$. Differentiating the two terms gives $-\pi$ and $p$ respectively.

$$
\nabla_u[-\pi^\top\log\operatorname{softmax}(u)]=p-\pi=(-.55,.55)^\top.\tag{5}
$$

A descent step raises the first logit and lowers the second. Search contributes a complete action distribution even when the observed game outcome provides only one scalar training signal for the value head.

## 5. From the equations to a decision

1. Initialize the root from the observation.
2. Expand using exact rules or learned latent dynamics and back up rewards plus values.
3. Train on visit targets and outcomes, including reward prediction in MuZero.

**Conditions.** Train on correctly aligned actions, rewards, value targets and player perspectives.

**Failure mode.** A learned simulator can be exploited by deeper search outside its training distribution.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Simulations | search effort | prior dominates | slow decisions |
| Visit temperature | target spread | premature certainty | weak preference |

**Strengths**

- Search improves targets
- Can use abstract dynamics

**Weaknesses**

- High simulation cost
- Model exploitation

**Time and space.** For $N$ simulations of depth $H$, branching $m$ and expansion cost $C$, search uses $O(N(Hm+C))$ work and $O(Nm)$ statistics plus cached states.

## 6. Experiment

Compare prior-guided root search with exact and biased learned leaf scores. Fit one policy logit update to the final visit distribution.

<details>
<summary>Interpret the comparison</summary>

This isolates search and policy distillation. Fixed leaf estimates stand in for larger networks. Inspect whether extra simulations correct a systematically biased model.

</details>

## 7. Problem set

1. Can two observations share a latent state without sharing pixels?
2. Find entry $(1,1)$ of **Mean root score** by pairing the first row of **Visit proportions** with the first column of **Child values**. Predict the output shape first.
3. Compare prior-guided root search with exact and biased learned leaf scores. Fit one policy logit update to the final visit distribution.
4. How does a search tree produce a supervised target? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/32_alphazero_muzero.ipynb) · [Monte Carlo Tree Search (MCTS)](../notes/10_mcts.md) · [World Models](../notes/30_world_models.md)

Further reading · [Research paper](https://arxiv.org/abs/1911.08265)
