# 05.2h · Rainbow DQN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/18_rainbow.md) · [Full lecture](../lectures/18_rainbow.md) · [Problem set](../notebooks/18_rainbow.ipynb)

### 1. The Big Picture (What & Why)

**Where do the six improvements to DQN enter a single update?**

A rare success is three moves away. A learner needs to revisit the trajectory, propagate the reward and represent the possibility of failure.

- **What is it?** Rainbow combines double selection, dueling heads, prioritized replay, multi-step targets, categorical returns and noisy layers.
- **Why use it?** These changes address different problems in exploration, representation and credit assignment.
- **Real-world analogy.** Trace a parcel through six processing stations and identify what each changes.
- **Best used for.** Discrete-action benchmarks where replay and distributional targets are feasible.

### 2. How It Works (Intuition & Algorithm)

1. Sample a prioritized sequence collected with noisy parameters.
2. Select using online expected returns and gather frozen probabilities.
3. Shift their support by accumulated rewards, project and fit the chosen head.

### 3. Visual / Diagram

~~~text
noisy dueling scores
   |
   +--> prioritized sequences
   |
   +--> double action choice
   |
   +--> project and fit atoms
~~~

![noisy dueling scores → prioritized sequences → double action choice → project and fit atoms](../diagrams/18_rainbow.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $k$ | steps before bootstrap |
| $z_j$ | return atom |
| $p_j$ | target probability at selected action |
| $M$ | projection matrix |
| $q$ | online atom probabilities |
| $w$ | replay weight |

$$
b_j=\sum_{l=0}^{k-1}\gamma^l r_l+\gamma^k z_j,\qquad m=Mp\tag{1}
$$

$$
L=-w\sum_jm_j\log q_j\tag{2}
$$

Here $r_l$ is the reward at offset $l$ and $\gamma$ the discount. Stop accumulating at a terminal transition and remove its bootstrap term. Each column of $M$ divides one shifted atom $b_j$ between adjacent support points. For action $a$ among $m_A$ actions, combine value logits $v$ and advantage logits $h$ as $u_{aj}=v_j+h_{aj}-\sum_b h_{bj}/m_A$ before normalizing over atoms.

For the selected action, $\partial\log q_j/\partial u_i=\mathbf1[i=j]-q_i$ by differentiating $u_j-\log\sum_l e^{u_l}$. With fixed target and weight, summing against $-wm_j$ and using $\sum_jm_j=1$ gives

$$
\nabla_u L=w(q-m).\tag{3}
$$

The gradient reaches $v$ unchanged and reaches $h_b$ multiplied by $\mathbf1[b=a]-1/m_A$. The two-action example thus uses factors $1/2$ and $-1/2$. The noisy layers affect exploration. The replay sampler changes which gradients are seen. Neither changes the projection's mass constraint.

#### Worked example

Find entry $(1,1)$ of **New mass** by pairing the first row of **Projection** with the first column of **Target mass**. Predict the output shape first.

![Projection times Target mass gives New mass.](../diagrams/matrix/18_rainbow.svg)

$$
\begin{bmatrix}1/2&0&0\\1/2&1&1/2\\0&0&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1/5\\2/5\\2/5\end{bmatrix}=\begin{bmatrix}1/10\\7/10\\1/5\end{bmatrix}\tag{4}
$$

The first entry is $(1/2)(1/5) + (0)(2/5) + (0)(2/5)=1/10$. On support 0, 1, 2 the shifted locations .5, 1 and 1.5 produce probabilities .1, .7 and .2 with mean 1.1.

**Key assumptions.** Sequences must be contiguous within episodes. Mask a terminal before projection.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Backup length | reward span | slow propagation | off-policy bias |
| Atom range | tail coverage | clipping | coarse bins |

**Strengths**

- Multiple improvements interact
- Models uncertainty in returns

**Weaknesses**

- Complex ablation
- Many coupled settings

**Time and space.** With $m$ actions and $K$ atoms, head scoring costs $O(mK)$ per state. A batch of $B$ needs $O(B(mK+k))$ target work plus network passes and replay.

### 6. Practical Checks & Companion Notebook

**Experiment.** Isolate the update after replay sampling. Use double selection, a two-step return, dueling logits and a weighted gradient. Compare the target means before and after projection.

**Sanity check.** This is an update exercise with supplied network outputs and sampling weight. It omits environment training and learned parameter noise.

[Open the problem set](../notebooks/18_rainbow.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Changing six components together cannot identify the source of a gain.

**Self-test.** What is lost when a multi-step target exceeds the support?

<details>
<summary>Worked solution</summary>

If an atom of mass .2 moves from 2 to 3 while the maximum support is 2, clipping removes .2 from its contribution to the mean. Normalization alone cannot detect this error.

</details>

**Related topics.** [C51 (Distributional RL)](../notes/19_c51.md) · [Prioritized Experience Replay](../notes/17_prioritized_replay.md)
