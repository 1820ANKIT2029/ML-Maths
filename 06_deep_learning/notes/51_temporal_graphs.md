# 06.7f · Temporal Graph Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/51_temporal_graphs.md) · [Full lecture](../lectures/51_temporal_graphs.md) · [Problem set](../notebooks/51_temporal_graphs.ipynb)

### 1. The Big Picture (What & Why)

**Which interactions are legal evidence for a prediction at noon?**

A graph of messages aggregated across a whole day contains future contacts. It cannot support an honest noon forecast.

Temporal graph networks maintain node memories that change as timestamped events arrive.

### 2. How It Works (Intuition & Algorithm)

Read both memories immediately before the event. Predict its likelihood, then use the observed event to update the affected rows.

~~~text
read prior memory
   |
   +--> score event
   |
   +--> build messages
   |
   +--> update endpoints
~~~

### 3. Visual / Diagram

![read prior memory → score event → build messages → update endpoints](../diagrams/51_temporal_graphs.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $M(t^-)$ | node memory before t |
| $u,v$ | event endpoints |
| $e_t$ | event features |
| $\Delta t$ | time since update |
| $g$ | decoder |
| $p_{uv},\sigma$ | event probability and logistic sigmoid |
| $U$ | memory update function |

$$
p_{uv}(t)=\sigma(g(M_u(t^-),M_v(t^-),\Delta t))\tag{1}
$$

Use prior memory to score the event. Once it occurs, form messages from its endpoints, attributes and elapsed time. Let $B$ be event messages and $T$ a destination selector.

$$
M(t)=U(M(t^-),T^\top B)\tag{2}
$$

Apply the GRU or other update only to rows with incoming messages. A zero message alone need not make a GRU return its previous state. Minimize binary log loss on observed events and negatives drawn using time-appropriate information. The learned probability generally refers to this sampled classification task. Inferring an absolute event probability would also require the sampling rates and an event window. Score events tied in time before writing their messages when their order is unknown.

**Key assumptions.** The prediction time precedes the memory update. Only information available by that time may be used for neighbors and negative examples.

#### Worked example

Find entry $(1,1)$ of **Increments** by pairing the first row of **Event routing** with the first column of **Messages**. Predict the output shape first.

![Event routing times Messages gives Increments.](../diagrams/matrix/51_temporal_graphs.svg)

$$
\begin{bmatrix}1&0\\0&1\\0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\3\end{bmatrix}=\begin{bmatrix}2\\3\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(3)=2$. Only the first two nodes receive increments. A prediction computed with those increments already applied could reveal the event it is supposed to predict.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Memory decay | forgetting speed | obsolete information | lost history |

**Strength.** Captures evolving interactions.

**Limitation.** Out-of-order updates distort the state.

**Time and space.** For $n$ nodes and width $d$, memories cost $O(nd)$. Updating two dense gated cells costs $O(d^2)$ per event.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare scores just before and after a known event in a simplified decayed-memory model. Test prefix invariance.

**Sanity check.** The post-update curve contains the event itself. Changing the final event cannot change any earlier valid prediction.

[Open the problem set](../notebooks/51_temporal_graphs.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why does a random edge split risk leakage?

<details>
<summary>Worked argument</summary>

A later training contact can update memory before a held-out earlier contact is scored. Then the feature is a function of the future even with no repeated edges. Process a chronological split and audit every feature timestamp.

</details>

**Related topics.** [MPNN](../notes/49_mpnn.md) · [Vanilla RNN](../notes/24_rnn.md)
