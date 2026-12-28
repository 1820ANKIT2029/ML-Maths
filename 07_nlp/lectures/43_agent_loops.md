# 07.4m · ReAct, MRKL and AutoGPT Loops

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/43_agent_loops.md) · [Lecture](../lectures/43_agent_loops.md) · [Notebook](../notebooks/43_agent_loops.ipynb)

**Syllabus coverage.** ReAct, MRKL, AutoGPT Loops

## 1. Why can repeated planning continue even after useful progress stops?

ReAct alternates deliberation with actions and observations. MRKL routes tasks to specialized modules. AutoGPT-style systems maintain objectives, memory and a repeated planning loop. All require a testable stopping rule.

![goal and memory → select module → observe progress → stop or retry](../diagrams/43_agent_loops.svg)

Separate planning from dispatch and observation. Record a compact progress state, test the goal after each action, and stop on success, repeated state or exhausted budget.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $Q$ | n by n transitions among unfinished states |
| $b$ | one-step success probabilities |
| $v_k$ | success by k steps |
| $I$ | identity |
| $k$ | number of steps allowed |
| $v_\infty$ | eventual success probabilities |

$$
v_0=0,\qquad v_{k+1}=b+Qv_k\tag{1}
$$

Condition on the first step. Success ends the process, failure contributes zero, and unfinished states continue. Substitute repeatedly to obtain a finite geometric sum. For spectral radius below one the remaining mass vanishes.

$$
v_k=\sum_{j=0}^{k-1}Q^jb,\qquad v_\infty=(I-Q)^{-1}b\tag{2}
$$

Transitions must have nonnegative probabilities with row sums of $Q$ plus $b$ at most one. A closed retry cycle can violate the convergence assumption. Cap retries and stop on repeated unchanged states.

## 3. A worked example

Use **Retry map** as the left matrix and **Immediate success** as the right. Predict the shape of **Next-step contribution** and compute the top-left entry.

![Retry map times Immediate success gives Next-step contribution](../diagrams/matrix/43_agent_loops.svg)

$$
\begin{bmatrix}1/2&1/5\\0&3/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1/5\\3/10\end{bmatrix}=\begin{bmatrix}4/25\\9/50\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1/5) + (1/5)(3/10)=4/25$. The first entry is 0.16. Adding 0.2 immediate success gives a two-step success probability of 0.36.

## 4. What if a state always retries itself?

For a one-state system $Q=[1]$ and $b=0$, all finite success estimates are zero. The infinite inverse is undefined and expected completion time is unbounded.

### How many actions are expected before termination?

Let $t$ count expected actions from each unfinished state. One action is used immediately and continuation contributes $Qt$. Thus $(I-Q)t=\mathbf1$. In the example the second state takes $1/(1-0.6)=2.5$ actions and the first takes $(1+0.2(2.5))/0.5=3$.

### Why the inverse needs a hypothesis

For $S_k=I+Q+\cdots+Q^{k-1}$, multiplication gives $(I-Q)S_k=I-Q^k$. When the spectral radius is below one, $Q^k$ tends to zero and $S_k$ tends to $(I-Q)^{-1}$. Multiplying by $b$ gives eventual success. Multiplying by $\mathbf1$ instead sums the probabilities of still needing each successive action, giving the expected count. The two quantities can behave differently when a state never terminates.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Retry limit | opportunities to recover | avoidable failures | loops and cost |

**Strength.** Observations can correct a bad initial choice.

**Assumptions and limitations.** A stationary transition matrix is only a diagnostic approximation. Test repeated-state handling.

**Time and space.** A dense $k$-step calculation needs $O(kn^2)$ work and $O(n^2)$ storage.

## 6. Experiment

Simulate the probability recurrence with a finite cap and compare the limit from a linear solve.

<details>
<summary>Interpret the diagnostic</summary>

The first state's two-step value is 0.36 and success eventually plateaus below one.

</details>

## 7. Problem set

1. What if a state always retries itself?
2. Use **Retry map** as the left matrix and **Immediate success** as the right. Predict the shape of **Next-step contribution** and compute the top-left entry.
3. Simulate the probability recurrence with a finite cap and compare the limit from a linear solve.

[Open the problem set](../notebooks/43_agent_loops.ipynb) · [LLM Agents and Tool Use](../notes/39_agents.md) · [Function and Tool Calling](../notes/40_tool_calling.md)

Further reading · [ReAct](https://arxiv.org/abs/2210.03629) · [MRKL Systems](https://arxiv.org/abs/2205.00445)
