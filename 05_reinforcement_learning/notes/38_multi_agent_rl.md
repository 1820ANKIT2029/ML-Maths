# 05.5d · Multi-Agent RL (MARL)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/38_multi_agent_rl.md) · [Full lecture](../lectures/38_multi_agent_rl.md) · [Problem set](../notebooks/38_multi_agent_rl.ipynb)

### 1. The Big Picture (What & Why)

**Why does the environment change while both learners improve?**

Two drivers choose lanes at the same time. The return for one lane depends on which lane the other driver learns to prefer.

- **What is it?** Multi-agent RL studies interacting policies whose joint actions affect rewards and transitions.
- **Why use it?** A fixed single-agent transition model becomes unreliable when other agents change their behavior.
- **Real-world analogy.** Two players adjusting their strategies between rounds.
- **Best used for.** Cooperative, competitive and mixed-interest decisions.

### 2. How It Works (Intuition & Algorithm)

1. Specify each agent's observations and rewards.
2. Sample simultaneous actions and estimate returns.
3. Evaluate against frozen opponents as well as co-trained policies.

### 3. Visual / Diagram

~~~text
local observations
   |
   +--> joint action
   |
   +--> individual rewards
   |
   +--> policy updates
~~~

![local observations → joint action → individual rewards → policy updates](../diagrams/38_multi_agent_rl.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $A$ | row-player payoff matrix |
| $p,q$ | row and column mixed strategy columns |
| $v$ | expected row payoff |
| $e_i$ | pure action i |

$$
v=p^\top A q,\qquad u=Aq\tag{1}
$$

$$
\max_p\min_q p^\top A q\tag{2}
$$

The second equation describes a two-player zero-sum special case. Entry $u_i=e_i^\top A q$ is the payoff of row action $i$. Its value changes by $e_i^\top A\Delta q$ when the opponent changes. The column player minimizes the same scalar.

For matching pennies with diagonal 1 and off-diagonal −1, write $p_1=x,q_1=y$. Expanding gives

$$
v=(2x-1)(2y-1).\tag{3}
$$

Either player can guarantee zero by randomizing equally. A deterministic best response to yesterday's opponent may become exploitable today.

#### Worked example

Find entry $(1,1)$ of **Pure payoffs** by pairing the first row of **Payoff matrix** with the first column of **Opponent**. Predict the output shape first.

![Payoff matrix times Opponent gives Pure payoffs.](../diagrams/matrix/38_multi_agent_rl.svg)

$$
\begin{bmatrix}1&-1\\-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4\\1/4\end{bmatrix}=\begin{bmatrix}1/2\\-1/2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(3/4) + (-1)(1/4)=1/2$. The best immediate row action earns .5. If the column player reverses its probabilities, the very same action earns −.5.

**Key assumptions.** This matrix analysis assumes simultaneous independent choices and opposite payoffs.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Learning rate | policy changes | slow adaptation | cycles |
| Opponent pool | strategy diversity | overfitting | expensive evaluation |

**Strengths**

- Models strategic response
- Enables coordination

**Weaknesses**

- Nonstationarity
- Large joint spaces

**Time and space.** Two $m$-action players require $O(m^2)$ payoff storage and matrix work for all pure responses. Acting from one probability vector costs $O(m)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Update both players simultaneously with multiplicative weights. Compare exploitability of current and time-averaged row strategies.

**Sanity check.** This repeated matrix game isolates strategic drift. An average can be robust even when individual iterates cycle.

[Open the problem set](../notebooks/38_multi_agent_rl.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Using only self-play score can hide exploitable behavior.

**Self-test.** How can a zero observed payoff hide an exploitable strategy?

<details>
<summary>Worked solution</summary>

If the column player mixes uniformly, every row strategy gets zero. A deterministic row strategy nevertheless loses one against the appropriate pure response. For row probability $x$ the worst payoff is $-|2x-1|$.

</details>

**Related topics.** [Policy vs Value Functions (V★, Q★, A★)](../notes/03_policy_value_functions.md) · [AlphaZero / MuZero](../notes/32_alphazero_muzero.md)
