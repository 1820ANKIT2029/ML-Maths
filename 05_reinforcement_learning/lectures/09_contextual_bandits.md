# 05.1i · Contextual Bandits

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/09_contextual_bandits.md) · [Full lecture](../lectures/09_contextual_bandits.md) · [Problem set](../notebooks/09_contextual_bandits.ipynb)

## 1. How should the best action depend on the current customer?

Two offers appeal to different shoppers. A single global ranking hides this preference even when customer context is available before the choice.

A contextual bandit conditions an immediate reward decision on features and sees feedback only for the selected action. Ordinary bandits average over users who may need opposite decisions.

![observe features → score actions → select one → update selected model](../diagrams/09_contextual_bandits.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $x$ | d-vector of context |
| $X_a,y_a$ | rows and responses observed for arm a |
| $V_a$ | regularized d by d Gram matrix |
| $w_a$ | reward coefficients |
| $\lambda,c$ | ridge and optimism strengths |

$$
V_a=\lambda I+X_a^\top X_a,\qquad \hat w_a=V_a^{-1}X_a^\top y_a\tag{1}
$$

$$
a_t=\arg\max_a[x^\top\hat w_a+c\sqrt{x^\top V_a^{-1}x}]\tag{2}
$$

Minimize $\|y_a-X_aw\|^2+\lambda\|w\|^2$. The gradient is $2(V_aw-X_a^\top y_a)$. For $\lambda>0$ and nonzero $z$, $z^\top V_a z=\lambda\|z\|^2+\|X_a z\|^2>0$, so the zero of this gradient uniquely minimizes the objective. Take $c\ge0$. If the true coefficient error $e$ satisfies $e^\top V_a e\le c^2$, insert $V_a^{-1/2}V_a^{1/2}$ in $x^\top e$ and use Cauchy–Schwarz.

$$
|x^\top e|\le c\sqrt{x^\top V_a^{-1}x}.\tag{3}
$$

The bonus is large in poorly sampled directions. The update adds $xx^\top$ to $V_a$ and $xR_t$ to the right side.

## 3. A worked example

Find entry $(1,1)$ of **Reward scores** by pairing the first row of **Context rows** with the first column of **Arm coefficients**. Predict the output shape first.

![Context rows times Arm coefficients gives Reward scores.](../diagrams/matrix/09_contextual_bandits.svg)

$$
\begin{bmatrix}1&1\\1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&3/10\\2/5&-1/5\end{bmatrix}=\begin{bmatrix}9/10&1/10\\1/10&1/2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1/2) + (1)(2/5)=9/10$. The first user prefers arm one by .8 and the second prefers arm two by .4. Each row needs its own maximum.

## 4. Why can pulling one arm many times leave its bonus large for a new user?

Repeated features $(1,0)$ update only the first diagonal entry. For a query $(0,1)$ the squared uncertainty stays $1/\lambda$ regardless of the number of such pulls.

### Why does the uncertainty shrink most along the observed direction?

For a chosen arm, add one row $x$ to its design. For positive definite $V$, write $h=x^\top V^{-1}x$. Multiplying the proposed inverse on the left by $V+xx^\top$ gives $I+xx^\top V^{-1}-(1+h)xx^\top V^{-1}/(1+h)=I$.

$$
(V+xx^\top)^{-1}=V^{-1}-\frac{V^{-1}xx^\top V^{-1}}{1+x^\top V^{-1}x}.\tag{5}
$$

For a future query $u$, the reduction in squared uncertainty is $(u^\top V^{-1}x)^2/(1+x^\top V^{-1}x)$. It vanishes for orthogonal directions in this metric. For queries with equal $u^\top V^{-1}u$, Cauchy–Schwarz bounds the numerator by $(u^\top V^{-1}u)(x^\top V^{-1}x)$, attained when $u$ is parallel to nonzero $x$. This update uses quadratic work, though repeated numerical updates require care.

## 5. From the equations to a decision

1. Build one regularized least-squares system per action.
2. Score predicted reward plus directional uncertainty.
3. Update the chosen arm using the observed pair.

**Conditions.** Contexts are observed before acting. Rewards are approximately linear with well-behaved noise.

**Failure mode.** Missing feedback on the other arms is not a negative label.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Bonus scale | exploration | locks in errors | overexplores |
| Ridge | initial precision | unstable solve | biased coefficients |

**Strengths**

- Personalized choices
- Direction-specific exploration

**Weaknesses**

- Needs context coverage
- Linear misspecification

**Time and space.** For $K$ arms store $O(Kd^2)$. Direct solves cost $O(Kd^3)$ per round. Cached coefficients permit greedy scoring in $O(Kd)$.

## 6. Experiment

Compare LinUCB with a fixed global arm on alternating contexts. Keep unobserved payoffs outside the update.

<details>
<summary>Interpret the comparison</summary>

The evaluator knows both expected scores. The fitted models see only the selected binary reward.

</details>

## 7. Problem set

1. Why can pulling one arm many times leave its bonus large for a new user?
2. Find entry $(1,1)$ of **Reward scores** by pairing the first row of **Context rows** with the first column of **Arm coefficients**. Predict the output shape first.
3. Compare LinUCB with a fixed global arm on alternating contexts. Keep unobserved payoffs outside the update.
4. Why does the uncertainty shrink most along the observed direction? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/09_contextual_bandits.ipynb) · [Multi-Armed Bandits (stationary & non-stationary)](../notes/08_multi_armed_bandits.md) · [Offline RL (Batch RL)](../notes/40_offline_rl.md)

Further reading · [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)
