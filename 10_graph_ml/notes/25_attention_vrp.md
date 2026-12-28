# 10.5b · Attention Model for Vehicle Routing

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/25_attention_vrp.md) · [Lecture](../lectures/25_attention_vrp.md) · [Notebook](../notebooks/25_attention_vrp.ipynb)

### 1. The Big Picture (What & Why)

**How does a routing policy decide whether to serve another customer or return to the depot?**

A delivery vehicle has limited capacity. The attention model embeds customers using their coordinates and demands, then combines those embeddings with the current location and remaining capacity. A feasibility mask changes after every visit.

### 2. How It Works (Intuition & Algorithm)

~~~text
Encode the customer set and depot
      |
      v
Use capacity and current position to mask the next choice
      |
      v
Sample feasible routes and reward shorter total travel
~~~

### 3. Visual / Diagram

![Attention Model for Vehicle Routing · Demand four exceeds remaining capacity. Returning to the depot restores capacity, making B eligible on the next trip.](../diagrams/25_attention_vrp.svg)

Demand four exceeds remaining capacity. Returning to the depot restores capacity, making B eligible on the next trip.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $K$ | node keys with width d |
| $q_t$ | decoder query from current route state |
| $C$ | positive logit clipping scale |
| $m_t$ | feasibility mask |
| $D$ | pairwise distance matrix |
| $\pi$ | route including depot visits |
| $b$ | baseline cost |

$$
u_t=C\tanh(Kq_t/\sqrt d),\qquad p_t=\operatorname{softmax}(u_t+m_t),\qquad L(\pi)=\sum_t D_{\pi_t,\pi_{t+1}}\tag{1}
$$

In capacitated routing without split deliveries, mask completed customers and those with demand above remaining capacity. Let depot visits refill the vehicle. Avoid an empty depot-to-depot move while work remains. A fixed depot and closed trips specify the start and end. Assume each demand fits a full vehicle.

$$
\nabla_\theta E[L]=E\left[(L-b)\sum_t\nabla_\theta\log p_{\theta,t}(\pi_t)\right]\tag{2}
$$

Fix the instance and assume costs and hard feasibility rules are independent of $\theta$. For a feasible route the chain rule gives $p_\theta(\pi)=\prod_t p_{\theta,t}(\pi_t\mid\pi_{<t})$. Differentiate $\sum_\pi L(\pi)p_\theta(\pi)$ over the fixed finite support. Each term becomes $L(\pi)p_\theta(\pi)\sum_t\nabla_\theta\log p_{\theta,t}(\pi_t\mid\pi_{<t})$. A baseline independent of the sampled actions given the instance has zero expected score contribution. Descending this estimate reinforces below-baseline cost routes. A greedy rollout policy can provide b.

#### Worked example

Multiply **Customer keys** by **Route query**. Predict the shape of **Query scores** and compute its top-left entry.

![Customer keys times Route query gives Query scores](../diagrams/matrix/25_attention_vrp.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\end{bmatrix}=\begin{bmatrix}1\\2\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(2)=1$. Before scaling, the third score is three and the second is two. If the second customer is infeasible, set its masked logit to negative infinity regardless of its learned appeal.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Clipping scale | logit contrast | near-uniform choices | prematurely sharp choices |

**Strength.** Explicit capacity checks integrate constraints into decoding.

**Assumptions and limitations.** The shortest feasible immediate step need not lead to a good complete route. Validate every trip separately.

**Time and space.** A dense attention layer uses $O(n^2d+nd^2)$ work and $O(n^2+nd)$ storage. T decoding steps score $O(Tn)$ candidates.

### 6. Practical Checks & Companion Notebook

**Experiment.** Decode a miniature route using fixed preferences, a five-unit vehicle and explicit depot actions. Compute distance and verify every load.

**Sanity check.** A depot visit must precede service that would overdraw capacity. Each customer is served once and the tour ends at the depot.

[Open the problem set](../notebooks/25_attention_vrp.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why include remaining capacity in the query if there is a mask?**

<details>
<summary>Worked solution</summary>

The mask enforces feasibility. Capacity also affects which of several feasible moves leaves a useful remainder.

</details>

**Related topics.** [Pointer Networks](../notes/24_pointer_networks.md) · [POMO · Policy Optimization with Multiple Optima](../notes/26_pomo.md) · [NeuroLKH · Learned Guidance for Tour Search](../notes/27_neurolkh.md)

Further reading · [AM](https://arxiv.org/abs/1803.08475) · [Pointer](https://arxiv.org/abs/1506.03134)
