# 07.4i · LLM Agents and Tool Use

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/39_agents.md) · [Lecture](../lectures/39_agents.md) · [Notebook](../notebooks/39_agents.ipynb)

**Syllabus coverage.** LLM Agents & Tool Use

## 1. When is another tool call worth its cost?

An agent chooses an action, observes a result and updates its working state. For a factual question it might answer now or consult a local catalog. A useful policy considers information gain, delay and failure.

![working state → choose action → observe result → stop or revise](../diagrams/39_agents.svg)

List possible actions and their permitted inputs. Estimate success, delay and cost for each, compare them with stopping and revise the state only after a verified observation.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $P_a$ | state transition matrix under action a |
| $r_a$ | immediate utility vector |
| $v$ | state values |
| $\gamma$ | discount $0\le\gamma<1$ for continuing tasks, also allowing one at finite horizon |
| $c$ | call cost |
| $Q_a$ | one expected action value per state |
| $u$ | immediate answer utility |
| $v^+$ | updated state values |

$$
Q_a=r_a-c\mathbf1+\gamma P_a v\tag{1}
$$

Each row averages the value of possible successor states. Subtract cost once per call. Compare every permitted call with immediate answer utility $u$.

$$
v^+=\max(u,Q_1,\ldots,Q_k)\tag{2}
$$

The maximum is componentwise over $k$ call types. This finite-state abstraction assumes that the state contains the relevant history. Real tool outputs can be unreliable. Check provenance and use explicit time and action budgets.

## 3. A worked example

Use **Call outcomes** as the left matrix and **Future values** as the right. Predict the shape of **Expected value** and compute the top-left entry.

![Call outcomes times Future values gives Expected value](../diagrams/matrix/39_agents.svg)

$$
\begin{bmatrix}4/5&1/5\\3/10&7/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}4/5\\3/10\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(1) + (1/5)(0)=4/5$. For zero immediate reward, discount one on a single remaining step and cost 0.1, the first state has net value 0.7. Answering for 0.75 is better.

## 4. What is the break-even call cost?

Subtract the answer utility from expected discounted value plus immediate reward. Above that difference calling has lower utility.

### Can a perfect observation be worth less than a cheap guess?

For two equally likely states and unit reward for a correct guess, guessing is worth 0.5. Perfect information raises expected accuracy to one but a cost of 0.6 reduces net value to 0.4. Immediate guessing wins under this utility.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Call budget | maximum actions | premature answers | wasted calls |

**Strength.** External observations can resolve uncertainty.

**Assumptions and limitations.** An evaluator must count invalid actions and cost as well as success.

**Time and space.** A dense backup over $n$ states and $k$ actions takes $O(kn^2)$ time and transition storage.

## 6. Experiment

Vary the cost of a simulated lookup and find the boundary against an immediate reward of 0.55.

<details>
<summary>Interpret the diagnostic</summary>

For a single step with success probability 0.8 the two options tie at cost 0.25.

</details>

## 7. Problem set

1. What is the break-even call cost?
2. Use **Call outcomes** as the left matrix and **Future values** as the right. Predict the shape of **Expected value** and compute the top-left entry.
3. Vary the cost of a simulated lookup and find the boundary against an immediate reward of 0.55.

[Open the problem set](../notebooks/39_agents.ipynb) · [Function and Tool Calling](../notes/40_tool_calling.md) · [ReAct, MRKL and AutoGPT Loops](../notes/43_agent_loops.md)

Further reading · [ReAct](https://arxiv.org/abs/2210.03629)
