# 05.2f · Dueling DQN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/16_dueling_dqn.md) · [Full lecture](../lectures/16_dueling_dqn.md) · [Problem set](../notebooks/16_dueling_dqn.ipynb)

## 1. What should a network learn when most actions are interchangeable?

On a long straight road it helps to know that the car is far from danger even when small steering adjustments matter little.

A dueling network predicts a common state score and centered action differences. Independent action outputs must each learn the same shared component.

![shared features → value and advantage heads → center advantages → add state score](../diagrams/16_dueling_dqn.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $m$ | action count |
| $v$ | scalar output |
| $u$ | raw advantage column |
| $H$ | centering matrix |
| $y$ | TD target |
| $a$ | sampled action |

$$
H=I-\mathbf1\mathbf1^\top/m,\qquad q=v\mathbf1+Hu\tag{1}
$$

$$
L=(q_a-y)^2/2\tag{2}
$$

Without centering, shifting $v$ up and all advantages down leaves every prediction fixed. Since $\mathbf1^\top H=0$, the mean predicted score is exactly $v$.

$$
\partial L/\partial v=q_a-y,\qquad \nabla_uL=(q_a-y)He_a.\tag{3}
$$

Here $e_a$ is a unit vector. Even unchosen entries receive a gradient because the mean depends on them.

## 3. A worked example

Find entry $(1,1)$ of **Centered** by pairing the first row of **Centering** with the first column of **Raw advantages**. Predict the output shape first.

![Centering times Raw advantages gives Centered.](../diagrams/matrix/16_dueling_dqn.svg)

$$
\begin{bmatrix}1/2&-1/2\\-1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}5\\1\end{bmatrix}=\begin{bmatrix}2\\-2\end{bmatrix}\tag{4}
$$

The first entry is $(1/2)(5) + (-1/2)(1)=2$. The centered vector is $(2,-2)$. Adding state output 3 gives action values 5 and 1.

## 4. Is the state head always the optimal state value?

It is the uniform mean of the predicted action values. Their maximum is the optimal state value if predictions are exact optimal action values. In this example the mean is 3 and maximum 5.

### What is the rank of the advantage branch?

The centering matrix satisfies $H^\top=H$ and $H\mathbf1=0$. Squaring it and using $\mathbf1^\top\mathbf1=m$ yields

$$
H^2=I-2\mathbf1\mathbf1^\top/m+\mathbf1\mathbf1^\top/m=H.\tag{5}
$$

Every zero-sum vector is unchanged and the constant direction is removed. The rank is $m-1$. The scalar head restores the missing direction, giving exactly $m$ identifiable scores even though the raw outputs have $m+1$ components.

## 5. From the equations to a decision

1. Compute a scalar and an action vector from shared features.
2. Subtract the vector mean before adding the scalar.
3. Fit selected action scores to a frozen TD target.

**Conditions.** Use the same set of valid actions when computing the mean and greedy choice.

**Failure mode.** Centering identifies the decomposition but raw advantages can still shift together.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Shared width | representation | underfit | memory and overfit |
| Head width | specialization | weak differences | extra variance |

**Strengths**

- Shares baseline signal
- Keeps greedy ordering

**Weaknesses**

- Two heads
- Mean depends on action set

**Time and space.** A dense final layer of width $h$ costs $O(hm)$ parameters and work per state. A batch of $B$ costs $O(Bhm)$ for the heads.

## 6. Experiment

Train both heads directly for two fixed target values. Start twice with different constant offsets and compare losses and raw means.

<details>
<summary>Interpret the comparison</summary>

Centered predictions should share a learning curve while the unidentifiable raw mean keeps its initial offset.

</details>

## 7. Problem set

1. Is the state head always the optimal state value?
2. Find entry $(1,1)$ of **Centered** by pairing the first row of **Centering** with the first column of **Raw advantages**. Predict the output shape first.
3. Train both heads directly for two fixed target values. Start twice with different constant offsets and compare losses and raw means.
4. What is the rank of the advantage branch? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/16_dueling_dqn.ipynb) · [Policy vs Value Functions (V★, Q★, A★)](../notes/03_policy_value_functions.md) · [Deep Q-Networks (DQN)](../notes/14_dqn.md)

Further reading · [Research paper](https://arxiv.org/abs/1511.06581)
