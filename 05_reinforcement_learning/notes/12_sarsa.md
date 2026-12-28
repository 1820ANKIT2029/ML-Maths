# 05.2b · SARSA

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/12_sarsa.md) · [Full lecture](../lectures/12_sarsa.md) · [Problem set](../notebooks/12_sarsa.ipynb)

### 1. The Big Picture (What & Why)

**How much does a risky second choice cost an exploring agent?**

Continuing leads to an exit worth 2 and a pit worth minus 4. An agent occasionally slips into the pit. Stopping immediately pays 1.

- **What is it?** SARSA learns from the next action the behavior policy actually selects.
- **Why use it?** A greedy backup overlooks the cost of mistakes that an exploring policy will continue to make.
- **Real-world analogy.** Choose a path accounting for how reliably you can walk it.
- **Best used for.** On-policy learning when behavior during training matters.

### 2. How It Works (Intuition & Algorithm)

1. Choose an action from the behavior policy.
2. Observe the transition and sample the next action if needed.
3. Update and carry that sampled action forward.

### 3. Visual / Diagram

~~~text
state and action
   |
   +--> reward and successor
   |
   +--> sample next action
   |
   +--> reuse it after update
~~~

![state and action → reward and successor → sample next action → reuse it after update](../diagrams/12_sarsa.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Mean payoff** by pairing the first row of **Exit values** with the first column of **Behavior**. Predict the output shape first.

![Exit values times Behavior gives Mean payoff.](../diagrams/matrix/12_sarsa.svg)

$$
\begin{bmatrix}2&-4\end{bmatrix}\quad\times\quad\begin{bmatrix}4/5\\1/5\end{bmatrix}=\begin{bmatrix}4/5\end{bmatrix}\tag{4}
$$

The first entry is $(2)(4/5) + (-4)(1/5)=4/5$. The expected exit payoff is .8. Discounting by .9 gives .72, so stopping is preferable under this behavior.

**Key assumptions.** Use samples from the policy under evaluation and ensure coverage.

### 5. Key Hyperparameters & Trade-offs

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

### 6. Practical Checks & Companion Notebook

**Experiment.** Fix the exit policy at 20 percent pit probability. Estimate the value of continuing by SARSA over repeated excursions and compare with the greedy target.

**Sanity check.** The simulation forces the first action to isolate its conditional value. The actual sampled exit drives both the first target and the terminal update.

[Open the problem set](../notebooks/12_sarsa.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Resampling a different next action after the update breaks the intended trajectory.

**Self-test.** At which pit probability does the preference reverse?

<details>
<summary>Worked solution</summary>

For pit probability $p$, continuing has value $.9(2-6p)$. Set this equal to 1 to obtain $p=4/27$. Above this threshold the fixed continuation policy makes stopping better.

</details>

**Related topics.** [Q-Learning](../notes/11_q_learning.md) · [Exploration vs Exploitation (epsilon-greedy, UCB, Thompson Sampling)](../notes/04_exploration_exploitation.md)
