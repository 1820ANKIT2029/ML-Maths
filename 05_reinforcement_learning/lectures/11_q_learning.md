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

Condition on the current table and selected pair. If $p(r,s',d\mid s,a)$ is the transition law, the conditional mean target is $(TQ)(s,a)=\sum_{r,s',d}p(r,s',d\mid s,a)[r+\gamma(1-d)\max_b Q(s',b)]$, using an integral for continuous rewards. This is the optimal Bellman backup. Holding it fixed, differentiating half the squared error gives $Q(s,a)-y$. The outer product places the correction in just one cell.

The policy producing samples may choose a different successor action. The tabular Q-learning convergence theorem assumes a finite stationary model, bounded rewards, $0\le\gamma<1$, infinitely many visits to each pair and per-pair gains in $(0,1]$ chosen before the fresh transition with divergent sum and summable squares. Under these conditions the estimates converge to optimal values almost surely.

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

### Why do diminishing gains work in the general table?

For $|r|\le B$, the bound $C=\max(\|Q_0\|_\infty,B/(1-\gamma))$ holds by induction. Every target has magnitude at most $B+\gamma C\le C$ and each update is a convex combination. On visits to a fixed pair, write the target as its conditional mean plus noise $\xi_k$. The partial sums of $\alpha_k\xi_k$ form a martingale with bounded second moment for a fixed square-summable gain schedule, since the increments are orthogonal and $|\xi_k|\le2C$. The martingale convergence theorem gives almost sure convergence of the sum. For predictable random gains with almost surely summable squares, apply the same argument stopped before the cumulative sum of squared gains exceeds each integer, then let the integer increase.

Starting at zero, track $z_{k+1}=(1-\alpha_k)z_k+\alpha_k\xi_k$ for this pair. Fix $m\le k$ and let $w_{i,k}=\prod_{j=i+1}^k(1-\alpha_j)$, including $w_{k,k}=1$. Unrolling gives

$$
z_{k+1}=w_{m-1,k}z_m+\sum_{i=m}^k w_{i,k}\alpha_i\xi_i.
$$

For fixed $m$, $w_{m-1,k}\le\exp(-\sum_{j=m}^k\alpha_j)\to0$. Write $S_{i,k}=\sum_{j=i}^k\alpha_j\xi_j$. Substituting $\alpha_i\xi_i=S_{i,k}-S_{i+1,k}$ rewrites the remaining sum as

$$
w_{m,k}S_{m,k}+\sum_{i=m+1}^k(w_{i,k}-w_{i-1,k})S_{i,k}.
$$

These coefficients are nonnegative and sum to $w_{k,k}=1$. Convergence of the noise series makes every tail sum $S_{i,k}$ arbitrarily small for sufficiently large $m$, so $z_k\to0$.

Assemble these noise estimates into a table $Z$. Let $D=\limsup_t\|Q_t-Z_t-Q^*\|_\infty$. Subtracting the noise update at the visited pair gives $(Q_{t+1}-Z_{t+1})(s,a)=(1-\alpha_k)(Q_t-Z_t)(s,a)+\alpha_k(TQ_t)(s,a)$. Since $Z_t\to0$ and $T$ contracts by $\gamma$, eventually every such target lies within $\gamma(D+\epsilon)$ of its optimal value for any $\epsilon>0$. Every pair is revisited and the product above removes old errors. Finiteness therefore gives $D\le\gamma(D+\epsilon)$, hence $D=0$. The fixed gain in the deterministic fork illustrates a special case.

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
