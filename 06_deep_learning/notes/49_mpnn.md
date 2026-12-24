# 06.7d · MPNN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/49_mpnn.md) · [Full lecture](../lectures/49_mpnn.md) · [Problem set](../notebooks/49_mpnn.ipynb)

### 1. The Big Picture (What & Why)

**How can an edge change the message it carries?**

Two towns may have identical neighboring populations yet very different travel times because roads have different capacities.

A message passing neural network builds an edge-specific message and combines all incoming messages before updating each node.

### 2. How It Works (Intuition & Algorithm)

Gather endpoints into edge rows, compute one message per edge and sum messages at destinations before updating node features.

~~~text
gather endpoints
   |
   +--> compute messages
   |
   +--> scatter sum
   |
   +--> update node
~~~

### 3. Visual / Diagram

![gather endpoints → compute messages → scatter sum → update node](../diagrams/49_mpnn.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $S,T$ | E by n source and target selectors |
| $H$ | node rows |
| $B$ | edge attributes |
| $M$ | message rows |
| $U$ | update map |
| $\phi,w$ | message function and scalar edge weights |
| $A_w$ | weighted destination-by-source matrix |

$$
M=\phi(SH,TH,B),\qquad H'=U(H,T^\top M)\tag{1}
$$

Each selector row contains one unit entry. Gathering duplicates nodes onto edges. The transpose then accumulates edge rows for their destinations. For scalar capacities $w$ an elementary message is a weighted source feature.

$$
A_w=T^\top\operatorname{diag}(w)S,\qquad A_w H=T^\top[\operatorname{diag}(w)SH]\tag{2}
$$

Changing the order of edges permutes both selectors and the messages. The scatter sum undoes that permutation. Learn $\phi$ and $U$ using the task loss on nodes, edges or a pooled graph representation.

**Key assumptions.** The stated invariance uses a permutation-invariant sum with selectors and features permuted together. An order-sensitive reducer behaves differently.

#### Worked example

Find entry $(1,1)$ of **Node sums** by pairing the first row of **Target transpose** with the first column of **Edge messages**. Predict the output shape first.

![Target transpose times Edge messages gives Node sums.](../diagrams/matrix/49_mpnn.svg)

$$
\begin{bmatrix}1&0&1\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\3\\5\end{bmatrix}=\begin{bmatrix}7\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(3) + (1)(5)=7$. Messages one and three arrive at node one. The result is $(7,3)$. Swapping source and destination reverses the direction of information.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Message width | information per edge | lossy aggregation | large buffers |

**Strength.** Supports rich edge features.

**Limitation.** Summation can merge distinct neighborhoods.

**Time and space.** For $E$ edges with per-message cost $C$ and width $h$, messages take $O(EC)$ work and up to $O(Eh)$ memory.

### 6. Practical Checks & Companion Notebook

**Experiment.** Construct edge-specific messages using three capacities. Verify edge-order invariance and inspect how one destination changes.

**Sanity check.** Only the receiver of the perturbed edge should change after a single linear aggregation.

[Open the problem set](../notebooks/49_mpnn.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** What does backpropagation do through a scatter sum?

<details>
<summary>Worked argument</summary>

For $Y=T^\top M$ and incoming gradient $G$, the differential pairing is $\operatorname{tr}(G^\top T^\top dM)$. Thus $\nabla_M L=TG$. Every edge receives the gradient of its destination.

</details>

**Related topics.** [GraphSAGE](../notes/48_graphsage.md) · [GIN](../notes/50_gin.md)
