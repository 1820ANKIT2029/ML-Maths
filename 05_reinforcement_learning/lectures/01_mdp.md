# 05.1a · Markov Decision Processes (MDP)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/01_mdp.md) · [Full lecture](../lectures/01_mdp.md) · [Problem set](../notebooks/01_mdp.ipynb)

## 1. What information should a robot remember before deciding?

A cart can send a parcel now or recharge. A delivery earns four credits, but an empty battery rules out the next trip. Two visits to the same location can require different decisions.

A Markov decision process describes how a choice changes both the immediate reward and the next state. A static predictor can rank today's deliveries while ignoring how a depleted battery changes tomorrow's options.

![state s → choose action a → reward and next state → repeat](../diagrams/01_mdp.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $n,m$ | numbers of states and actions |
| $P_a$ | n by n transition matrix for action a |
| $r_a$ | n-vector of expected one-step rewards |
| $\pi(a\mid s)$ | action probability in state s |
| $\mu$ | initial state probability column |
| $\gamma$ | discount in [0,1) |

$$
P_a(i,j)=P(S_{t+1}=j\mid S_t=i,A_t=a),\quad (P_\pi)_{ij}=\sum_a\pi(a\mid i)P_a(i,j)\tag{1}
$$

$$
J(\pi)=E_\pi\!\left[\sum_{t=0}^\infty\gamma^tR_{t+1}\right]=\mu^\top V^\pi\tag{2}
$$

Let $R_{t+1}$ be the reward after action $A_t$ and let $V^\pi_i$ be expected return starting at state $i$. The Markov assumption says that the conditional law of the next state and reward given the history and action depends on that history through $S_t$ alone. It does not require successive states to be independent.

Average the one-step reward over actions to obtain $r_\pi(i)=\sum_a\pi(a\mid i)r_a(i)$. By total probability the state distribution at time $t$ is the row $\mu^\top P_\pi^t$. Weighting each time's reward gives

$$
J(\pi)=\sum_{t\ge0}\gamma^t\mu^\top P_\pi^t r_\pi.\tag{3}
$$

Every transition row sums to one. For bounded rewards the tail therefore shrinks geometrically, so this series defines a finite objective. A stationary policy uses the same action distribution each time a state recurs.

## 3. A worked example

Find entry $(1,1)$ of **Expected next value** by pairing the first row of **Transitions** with the first column of **Future values**. Predict the output shape first.

![Transitions times Future values gives Expected next value.](../diagrams/matrix/01_mdp.svg)

$$
\begin{bmatrix}3/4&1/4\\1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\2\end{bmatrix}=\begin{bmatrix}7/2\\3\end{bmatrix}\tag{4}
$$

The first entry is $(3/4)(4) + (1/4)(2)=7/2$. Starting charged, a three-quarter chance of value 4 and one-quarter chance of value 2 yield 3.5. Starting depleted yields 3. Discount and add immediate reward only after this averaging.

## 4. Why does the expected next value stay between the smallest and largest state values?

Every row is a convex combination. If $l\le V_j\le u$, multiplying both inequalities by $P_{ij}\ge0$ and summing gives $l\le(PV)_i\le u$. A missing terminal outcome can break the row sum. Add an absorbing state with zero future value to represent it explicitly.

### How many discounted visits go to each state?

Put $x=\sum_{t\ge0}\gamma^t(P_\pi^\top)^t\mu$. This column counts expected visits, giving a visit at time $t$ weight $\gamma^t$. Split off the initial term and shift the index of the remaining series.

$$
x=\mu+\gamma P_\pi^\top x,\qquad J(\pi)=x^\top r_\pi.\tag{5}
$$

Multiplying by a row of ones gives $\mathbf1^\top x=1/(1-\gamma)$. Thus $(1-\gamma)x$ is a probability distribution. Solving for $x$ propagates frequencies forward. Solving the Bellman equation propagates future rewards backward. Both yield the same expected return.

## 5. From the equations to a decision

1. Record the battery and queue before dispatch.
2. Specify rewards and a distribution of successor states for every available action.
3. Choose a policy and compare its expected discounted return from a common starting distribution.

**Conditions.** Include all information needed to predict future dynamics. For a finite deadline, include remaining time.

**Failure mode.** Two histories with the same location but different batteries need not have the same transition law.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| State resolution | detail retained | aliases distinct situations | few visits per state |
| Planning horizon | future steps | misses depletion | extra computation |

**Strengths**

- Makes consequences explicit
- Supports exact small models

**Weaknesses**

- State count can explode
- Hidden information breaks the model

**Time and space.** Dense storage is $O(mn^2)$. Computing all expected next values costs $O(mn^2)$ per sweep. A stored deterministic policy takes constant time to query.

## 6. Experiment

Propagate a charged cart's state distribution for twelve steps. Does it forget its initial charge? Compare both initial states.

<details>
<summary>Interpret the comparison</summary>

If $p_t$ is the charged fraction, $p_{t+1}=3p_t/4+(1-p_t)/2=1/2+p_t/4$. The fixed point solves $3p/4=1/2$, giving $p=2/3$. Subtracting it gives $p_t-2/3=(1/4)^t(p_0-2/3)$, so the gap between the two paths also is multiplied by one quarter per step.

</details>

## 7. Problem set

1. Why does the expected next value stay between the smallest and largest state values?
2. Find entry $(1,1)$ of **Expected next value** by pairing the first row of **Transitions** with the first column of **Future values**. Predict the output shape first.
3. Propagate a charged cart's state distribution for twelve steps. Does it forget its initial charge? Compare both initial states.
4. How many discounted visits go to each state? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/01_mdp.ipynb) · [Bellman Equations (optimality & expectation)](../notes/02_bellman_equations.md) · [Partially Observable MDP (POMDP)](../notes/07_pomdp.md)

Further reading · [CS229, Reinforcement Learning and Control](https://cs229.stanford.edu/notes2020spring/cs229-notes12.pdf)
