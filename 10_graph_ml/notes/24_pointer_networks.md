# 10.5a · Pointer Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/24_pointer_networks.md) · [Lecture](../lectures/24_pointer_networks.md) · [Notebook](../notebooks/24_pointer_networks.ipynb)

### 1. The Big Picture (What & Why)

**How can a decoder name a choice from a list whose length changes?**

To visit cities, a decoder must return positions in the current input. A pointer network uses attention over input states as its output distribution. The number of available actions therefore follows the number of cities.

### 2. How It Works (Intuition & Algorithm)

~~~text
Encode each input position
      |
      v
Score positions using the current decoder state
      |
      v
Mask unavailable actions and point to the next item
~~~

### 3. Visual / Diagram

![Pointer Networks · A was selected earlier. The decoder redistributes all probability across B and C. These outputs refer to input positions.](../diagrams/24_pointer_networks.svg)

A was selected earlier. The decoder redistributes all probability across B and C. These outputs refer to input positions.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $H$ | n by d input-state rows |
| $s_t$ | decoder state |
| $W_h,W_s,v$ | learned attention projections and score vector |
| $m_t$ | mask with zero or negative infinity entries |
| $\pi_t$ | selected index |
| $p_t$ | distribution over positions |

$$
u_t=\tanh(HW_h^\top+\mathbf1(W_ss_t)^\top)v,\qquad p_t=\operatorname{softmax}(u_t+m_t)\tag{1}
$$

Each row receives the same projected query. The vector v reduces each hidden row to one logit. Use a zero mask on feasible positions and negative infinity elsewhere. Require at least one feasible action or stop. Feed the selected item to the decoder to generate another pointer.

$$
p(\pi\mid H)=\prod_t p_t[\pi_t],\quad L=-\sum_t\log p_t[\pi_t^*],\qquad \nabla_{u_t}L_t=p_t-e_{\pi_t^*}\tag{2}
$$

Each factor conditions on the previous selections. Use a fixed length, a deterministic stopping rule or include the probability of an explicit stop action. For a demonstration $\pi^*$, teacher forcing supplies the true prefix. Given its feasible set $F_t$ and target $c=\pi_t^*\in F_t$, the loss is $-u_{tc}+\log\sum_{i\in F_t}\exp(u_{ti})$. Differentiating gives the displayed probability minus the one-hot column $e_c$, with zero derivative outside $F_t$. A masked target has infinite loss. Backpropagate the token losses through the decoder. At inference update masks using actual selections. One ordering can be only one of several equivalent solutions.

#### Worked example

Multiply **Projected states** by **Score weights**. Predict the shape of **Raw logits** and compute its top-left entry.

![Projected states times Score weights gives Raw logits](../diagrams/matrix/24_pointer_networks.svg)

$$
\begin{bmatrix}1&0\\0&1\\0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}2\\1\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(1)=2$. The three scores are two, one and zero. The factors illustrate linear scoring. For an exact finite $\tanh$ realization, halve the first matrix and double the score weights. Entries zero and one half are attained at preactivations zero and $\tfrac12\log 3$. After excluding the first position, the remaining probabilities are $e/(e+1)$ and $1/(e+1)$, approximately 0.731 and 0.269.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Beam width | partial solutions retained | early mistakes persist | decoding grows costly |

**Strength.** Output size adapts naturally to each instance.

**Assumptions and limitations.** Greedy choices can be suboptimal. Standard sequence encoders can depend on the input ordering.

**Time and space.** With cached input projections and width d, scoring n positions at n steps costs $O(n^2d)$ plus $O(nd^2)$ for dense query projections and one step stores $O(nd)$ encoder states plus logits.

### 6. Practical Checks & Companion Notebook

**Experiment.** Decode three positions from fixed logits while updating the visited mask. Compare the first unmasked choice with later renormalized choices.

**Sanity check.** Each position must be selected exactly once and unavailable actions must receive probability zero.

[Open the problem set](../notebooks/24_pointer_networks.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why not use a fixed classifier over city names?**

<details>
<summary>Worked solution</summary>

A new instance can contain unseen cities. A pointer only needs to score the positions present now.

</details>

**Related topics.** [Attention Model for Vehicle Routing](../notes/25_attention_vrp.md) · [POMO · Policy Optimization with Multiple Optima](../notes/26_pomo.md)

Further reading · [Pointer](https://arxiv.org/abs/1506.03134) · [AM](https://arxiv.org/abs/1803.08475)
