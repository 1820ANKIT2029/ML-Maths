# 05.2c · Double Q-Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/13_double_q_learning.md) · [Full lecture](../lectures/13_double_q_learning.md) · [Problem set](../notebooks/13_double_q_learning.ipynb)

## 1. Why do equally good actions look too valuable?

Two actions both have true value zero. Each estimated value is sometimes high and sometimes low. Selecting the larger estimate preferentially selects positive errors.

Double Q-learning alternates between two tables so one chooses the next action and the other estimates its value. Using a noisy maximum for both jobs creates upward bias.

![table A selects → table B evaluates → update A → randomly exchange roles](../diagrams/13_double_q_learning.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $Q_A,Q_B$ | two state by action tables |
| $j$ | selected successor action |
| $r,d$ | reward and terminal indicator |
| $\alpha,\gamma$ | step size and discount |

$$
j=\arg\max_a Q_A(s',a),\quad y=r+\gamma(1-d)Q_B(s',j)\tag{1}
$$

$$
Q_A(s,a)\leftarrow Q_A(s,a)+\alpha(y-Q_A(s,a))\tag{2}
$$

Exchange the roles on the other coin outcome. To see the effect, let $X,Y$ be two zero-mean estimation errors for equal-valued actions. The identity $\max(X,Y)=(X+Y+|X-Y|)/2$ implies

$$
E[\max(X,Y)]=E[|X-Y|]/2.\tag{3}
$$

If the evaluation errors are independent of the selector and unbiased, their conditional expectation at its chosen index is zero. Shared data can weaken this independence.

## 3. A worked example

Find entry $(1,1)$ of **Cross estimate** by pairing the first row of **Chosen action** with the first column of **Evaluator values**. Predict the output shape first.

![Chosen action times Evaluator values gives Cross estimate.](../diagrams/matrix/13_double_q_learning.svg)

$$
\begin{bmatrix}0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}3/10\\-1/5\end{bmatrix}=\begin{bmatrix}-1/5\end{bmatrix}\tag{4}
$$

The first entry is $(0)(3/10) + (1)(-1/5)=-1/5$. The selector prefers action two. The other table scores it −.2 even though its own maximum is .3. It never reselects the action.

## 4. Can a perfectly unbiased evaluator lead to underestimation of the optimal value?

Yes. If true values are 1 and 0 and a noisy selector chooses the inferior option with probability .2, independent evaluation averages .8. The loss is the probability of a selection mistake times its true gap.

### What if both tables share estimation noise?

Consider two tied actions. Let table A's errors be independent standard normals and write table B's errors as $\rho A+\sqrt{1-\rho^2}Z$ with independent standard noise $Z$. Select index $j$ by A.

$$
E[B_j]=\rho E[\max(A_1,A_2)]=\rho/\sqrt{\pi}.\tag{5}
$$

The first equality uses independence of $Z$ and the selector. For the second, $A_1-A_2$ is centered normal with variance two, so by symmetry its expected absolute value is $2\int_0^\infty x e^{-x^2/4}/\sqrt{4\pi}\,dx=2/\sqrt{\pi}$. Substitute $u=x^2/4$ in this integral. Decoupling helps only to the extent the evaluation errors separate.

## 5. From the equations to a decision

1. Maintain two tables and explore from their sum.
2. Choose which table to update with a fair coin.
3. Select greedily in that table and evaluate using the other.

**Conditions.** Different table errors should be imperfectly correlated.

**Failure mode.** Maximizing both tables separately leaves selection bias in place.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Update split | relative data per table | A lags | B lags |
| Step size | adaptation | slow correction | large errors |

**Strengths**

- Reduces optimistic selection
- Tabular simplicity

**Weaknesses**

- Extra estimates
- Can underestimate

**Time and space.** Two tables take $2nm$ numbers. Updating or selecting among $m$ actions takes $O(m)$.

## 6. Experiment

Simulate one-step targets with a noisy terminal bandit. Compare same-table and cross-table backups as the action count increases.

<details>
<summary>Interpret the comparison</summary>

This isolates selection bias under independent errors. A trained pair need not attain zero bias.

</details>

## 7. Problem set

1. Can a perfectly unbiased evaluator lead to underestimation of the optimal value?
2. Find entry $(1,1)$ of **Cross estimate** by pairing the first row of **Chosen action** with the first column of **Evaluator values**. Predict the output shape first.
3. Simulate one-step targets with a noisy terminal bandit. Compare same-table and cross-table backups as the action count increases.
4. What if both tables share estimation noise? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/13_double_q_learning.ipynb) · [Q-Learning](../notes/11_q_learning.md) · [Double DQN](../notes/15_double_dqn.md)

Further reading · [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)
