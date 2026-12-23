# 05.5d · Multi-Agent RL (MARL)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/38_multi_agent_rl.md) · [Full lecture](../lectures/38_multi_agent_rl.md) · [Problem set](../notebooks/38_multi_agent_rl.ipynb)

## 1. Why does the environment change while both learners improve?

Two drivers choose lanes at the same time. The return for one lane depends on which lane the other driver learns to prefer.

Multi-agent RL studies interacting policies whose joint actions affect rewards and transitions. A fixed single-agent transition model becomes unreliable when other agents change their behavior.

![local observations → joint action → individual rewards → policy updates](../diagrams/38_multi_agent_rl.svg)

## 2. Mathematical formulation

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

## 3. A worked example

Find entry $(1,1)$ of **Pure payoffs** by pairing the first row of **Payoff matrix** with the first column of **Opponent**. Predict the output shape first.

![Payoff matrix times Opponent gives Pure payoffs.](../diagrams/matrix/38_multi_agent_rl.svg)

$$
\begin{bmatrix}1&-1\\-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4\\1/4\end{bmatrix}=\begin{bmatrix}1/2\\-1/2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(3/4) + (-1)(1/4)=1/2$. The best immediate row action earns .5. If the column player reverses its probabilities, the very same action earns −.5.

## 4. How can a zero observed payoff hide an exploitable strategy?

If the column player mixes uniformly, every row strategy gets zero. A deterministic row strategy nevertheless loses one against the appropriate pure response. For row probability $x$ the worst payoff is $-|2x-1|$.

### How expensive is a joint action table?

Let each of $N$ agents have $m$ choices. At one state there are $m^N$ joint actions. An additive factorization trades expressiveness for a smaller table.

$$
Q_{\rm total}(s,a_1,\ldots,a_N)=\sum_i Q_i(s,a_i).\tag{5}
$$

The maximum of this sum can be attained by independently maximizing each local term. But every additive two-agent matrix satisfies $Q_{11}+Q_{22}=Q_{12}+Q_{21}$. Matching pennies violates this identity. Its payoff depends on coordination in a way the additive form cannot express.

## 5. From the equations to a decision

1. Specify each agent's observations and rewards.
2. Sample simultaneous actions and estimate returns.
3. Evaluate against frozen opponents as well as co-trained policies.

**Conditions.** This matrix analysis assumes simultaneous independent choices and opposite payoffs.

**Failure mode.** Using only self-play score can hide exploitable behavior.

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

## 6. Experiment

Update both players simultaneously with multiplicative weights. Compare exploitability of current and time-averaged row strategies.

<details>
<summary>Interpret the comparison</summary>

This repeated matrix game isolates strategic drift. An average can be robust even when individual iterates cycle.

</details>

## 7. Problem set

1. How can a zero observed payoff hide an exploitable strategy?
2. Find entry $(1,1)$ of **Pure payoffs** by pairing the first row of **Payoff matrix** with the first column of **Opponent**. Predict the output shape first.
3. Update both players simultaneously with multiplicative weights. Compare exploitability of current and time-averaged row strategies.
4. How expensive is a joint action table? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/38_multi_agent_rl.ipynb) · [Policy vs Value Functions (V★, Q★, A★)](../notes/03_policy_value_functions.md) · [AlphaZero / MuZero](../notes/32_alphazero_muzero.md)

Further reading · [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)
