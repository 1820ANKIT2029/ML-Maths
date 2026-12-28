# 05.2b · SARSA

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/12_sarsa.md) · [Full lecture](../lectures/12_sarsa.md) · [Problem set](../notebooks/12_sarsa.ipynb)

## 1. How much does a risky second choice cost an exploring agent?

Continuing leads to an exit worth 2 and a pit worth minus 4. An agent occasionally slips into the pit. Stopping immediately pays 1.

SARSA learns from the next action the behavior policy actually selects. A greedy backup overlooks the cost of mistakes that an exploring policy will continue to make.

![state and action → reward and successor → sample next action → reuse it after update](../diagrams/12_sarsa.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $Q$ | state by action values |
| $\pi$ | behavior policy |
| $a'$ | sampled next action |
| $d$ | terminal flag |
| $\gamma,\alpha$ | discount and step size |

$$
y=r+\gamma(1-d)Q(s',a'),\quad a'\sim\pi(\cdot\mid s')\tag{1}
$$

$$
Q^+(s,a)=(1-\alpha)Q(s,a)+\alpha y\tag{2}
$$

For a nonterminal transition average over the sampled action. A selector row $e_{s'}^\top$ extracts its state and a probability column $\pi_{s'}$ weights its actions.

$$
E[y\mid r,s',Q]=r+\gamma e_{s'}^\top Q\pi_{s'}.\tag{3}
$$

Replacing the sample by this expectation gives Expected SARSA. For a fixed policy and table, write $Z=(r,s',d)$. The variance decomposition $\operatorname{Var}(y)=\operatorname{Var}(E[y\mid Z])+E[\operatorname{Var}(y\mid Z)]$ follows by expanding around $E[y\mid Z]$, since the residual has conditional mean zero. Expected SARSA retains the first term and removes the second.

## 3. A worked example

Find entry $(1,1)$ of **Mean payoff** by pairing the first row of **Exit values** with the first column of **Behavior**. Predict the output shape first.

![Exit values times Behavior gives Mean payoff.](../diagrams/matrix/12_sarsa.svg)

$$
\begin{bmatrix}2&-4\end{bmatrix}\quad\times\quad\begin{bmatrix}4/5\\1/5\end{bmatrix}=\begin{bmatrix}4/5\end{bmatrix}\tag{4}
$$

The first entry is $(2)(4/5) + (-4)(1/5)=4/5$. The expected exit payoff is .8. Discounting by .9 gives .72, so stopping is preferable under this behavior.

## 4. At which pit probability does the preference reverse?

For pit probability $p$, continuing has value $.9(2-6p)$. Set this equal to 1 to obtain $p=4/27$. Above this threshold the fixed continuation policy makes stopping better.

### What variance does Expected SARSA remove?

At the fork the successor payoff is 2 with probability .8 and −4 otherwise. Let $I$ indicate the good exit, so $y=.9(-4+6I)$. Since $I^2=I$, $\operatorname{Var}(I)=.8-.8^2=.8(.2)$. The random target has mean .72 and variance

$$
\operatorname{Var}(y)=.9^2(.8)(.2)(2-(-4))^2=4.6656.\tag{5}
$$

At fixed exit estimates and deterministic transition, replacing the sampled payoff by its policy mean removes this variance entirely. In a stochastic environment uncertainty about reward and successor state remains.

## 5. From the equations to a decision

1. Choose an action from the behavior policy.
2. Observe the transition and sample the next action if needed.
3. Update and carry that sampled action forward.

**Conditions.** Use samples from the policy under evaluation and ensure coverage.

**Failure mode.** Resampling a different next action after the update breaks the intended trajectory.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Step size | adaptation | slow tracking | high variance |
| Epsilon | exploration | missed states | persistently costly slips |

**Strengths**

- Accounts for exploration
- Simple incremental fit

**Weaknesses**

- Policy changes move targets
- Sensitive to action noise

**Time and space.** Store $O(nm)$ values. Updating a sampled pair costs $O(1)$ and epsilon-greedy selection scans $m$ actions.

## 6. Experiment

Fix the exit policy at 20 percent pit probability. Estimate the value of continuing by SARSA over repeated excursions and compare with the greedy target.

<details>
<summary>Interpret the comparison</summary>

The simulation forces the first action to isolate its conditional value. The actual sampled exit drives both the first target and the terminal update.

</details>

## 7. Problem set

1. At which pit probability does the preference reverse?
2. Find entry $(1,1)$ of **Mean payoff** by pairing the first row of **Exit values** with the first column of **Behavior**. Predict the output shape first.
3. Fix the exit policy at 20 percent pit probability. Estimate the value of continuing by SARSA over repeated excursions and compare with the greedy target.
4. What variance does Expected SARSA remove? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/12_sarsa.ipynb) · [Q-Learning](../notes/11_q_learning.md) · [Exploration vs Exploitation (epsilon-greedy, UCB, Thompson Sampling)](../notes/04_exploration_exploitation.md)

Further reading · [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)
