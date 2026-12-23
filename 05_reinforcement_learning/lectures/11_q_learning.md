# 05.2a · Q-Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/11_q_learning.md) · [Full lecture](../lectures/11_q_learning.md) · [Problem set](../notebooks/11_q_learning.ipynb)

## 1. Can a learner explore while estimating the return of greedy decisions?

At a fork, stopping pays one. Continuing pays zero now and leads to a choice between two and minus four. A learner may try the bad exit even after finding the good one.

Q-learning revises the value of a selected action using the best estimated next action. It can learn a greedy target policy from experience collected by another behavior policy.

![sample transition → maximize next row → form TD error → update one entry](../diagrams/11_q_learning.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $Q$ | n by m state-action table |
| $r,s'$ | sample reward and successor |
| $d$ | one for true termination |
| $\gamma,\alpha$ | discount and learning rate |
| $e_s,e_a$ | state and action unit columns |

$$
y=r+\gamma(1-d)\max_b Q(s',b)\tag{1}
$$

$$
Q^+=Q+\alpha[y-Q(s,a)]e_s e_a^\top\tag{2}
$$

The target is a sample of the optimal Bellman backup conditional on the current table and selected pair. Holding it fixed, differentiating half the squared error gives $Q(s,a)-y$. The outer product places the correction in just one cell.

The policy producing samples may choose a different successor action. With bounded rewards, a finite stationary discounted model, infinite visits and per-pair step sizes with divergent sum and summable squares, tabular estimates converge to optimal values almost surely.

## 3. A worked example

Find entry $(1,1)$ of **Table change** by pairing the first row of **Selected state** with the first column of **Action correction**. Predict the output shape first.

![Selected state times Action correction gives Table change.](../diagrams/matrix/11_q_learning.svg)

$$
\begin{bmatrix}1\\0\end{bmatrix}\quad\times\quad\begin{bmatrix}0&9/5\end{bmatrix}=\begin{bmatrix}0&9/5\\0&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0)=0$. The first action stays unchanged. Entry (1,2) is 1.8. A terminal reward of 2 can first make the next state’s best estimate 2. Discounting at .9 then moves a zero estimate of continuing to 1.8 with step size one.

## 4. Why is taking a maximum of expected values different from expecting the maximum of random outcomes?

Suppose each of two actions pays 2 in one of two equally likely worlds and 0 in the other, with opposite winners. Each expected payoff is 1, while selecting after observing the world yields 2. The backup maximizes learned conditional values at the observed successor.

### What is the fixed point at the fork?

Treat stopping and both exits as terminal transitions. Their values equal their immediate rewards. The only remaining Bellman equation is at the start for continuing.

$$
Q^*=\begin{bmatrix}1&.9\max(2,-4)\\2&-4\end{bmatrix}=\begin{bmatrix}1&1.8\\2&-4\end{bmatrix}.\tag{4}
$$

Once the best exit estimate is correct, each update to the continue entry multiplies its error by $1-\alpha$. With step .2, ten further visits leave $.8^{10}$ of the error. Count visits to this entry, not total episodes.

## 5. From the equations to a decision

1. Take an exploratory action and record reward and successor.
2. Use the greedy successor value unless the transition terminates.
3. Move the chosen entry toward that target.

**Conditions.** State indices must preserve the Markov property. Keep exploring every reachable action.

**Failure mode.** Masking every timeout as a terminal can erase future rewards. Mask only genuine termination when a time limit truncates a continuing task.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Step size | update magnitude | slow learning | noisy oscillations |
| Epsilon | random actions | poor coverage | costly behavior |

**Strengths**

- Simple table
- Off-policy learning

**Weaknesses**

- Needs coverage
- Maximization bias

**Time and space.** An update and a greedy decision each cost $O(m)$ for $m$ actions. Storage is $O(nm)$ for $n$ states.

## 6. Experiment

Train on the two-step fork using random behavior. Compare the learned continue value with the exact optimal target.

<details>
<summary>Interpret the comparison</summary>

A bad exploratory exit lowers realized reward without changing the greedy target once both exits are known.

</details>

## 7. Problem set

1. Why is taking a maximum of expected values different from expecting the maximum of random outcomes?
2. Find entry $(1,1)$ of **Table change** by pairing the first row of **Selected state** with the first column of **Action correction**. Predict the output shape first.
3. Train on the two-step fork using random behavior. Compare the learned continue value with the exact optimal target.
4. What is the fixed point at the fork? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/11_q_learning.ipynb) · [SARSA](../notes/12_sarsa.md) · [Double Q-Learning](../notes/13_double_q_learning.md)

Further reading · [CS229, Reinforcement Learning and Control](https://cs229.stanford.edu/notes2020spring/cs229-notes12.pdf)
