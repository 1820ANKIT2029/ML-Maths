# 06.7d · MPNN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/49_mpnn.md) · [Full lecture](../lectures/49_mpnn.md) · [Problem set](../notebooks/49_mpnn.ipynb)

**Syllabus coverage.** MPNN

## 1. How can an edge change the message it carries?

Two towns may have identical neighboring populations yet very different travel times because roads have different capacities.

A message passing neural network builds an edge-specific message and combines all incoming messages before updating each node.

![gather endpoints → compute messages → scatter sum → update node](../diagrams/49_mpnn.svg)

## 2. Mathematical formulation

Gather endpoints into edge rows, compute one message per edge and sum messages at destinations before updating node features.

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

## 3. A worked example

Find entry $(1,1)$ of **Node sums** by pairing the first row of **Target transpose** with the first column of **Edge messages**. Predict the output shape first.

![Target transpose times Edge messages gives Node sums.](../diagrams/matrix/49_mpnn.svg)

$$
\begin{bmatrix}1&0&1\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\3\\5\end{bmatrix}=\begin{bmatrix}7\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(3) + (1)(5)=7$. Messages one and three arrive at node one. The result is $(7,3)$. Swapping source and destination reverses the direction of information.

## 4. What does backpropagation do through a scatter sum?

For $Y=T^\top M$ and incoming gradient $G$, the differential pairing is $\operatorname{tr}(G^\top T^\top dM)$. Thus $\nabla_M L=TG$. Every edge receives the gradient of its destination.

### How does a directed graph become a matrix?

Let $S,T$ gather sources and destinations. Take edges $1\to2$ with weight 2 and $3\to2$ with weight 5. Compute the linear message operator.

$$
T^\top\operatorname{diag}(2,5)S=\begin{bmatrix}0&0&0\\2&0&5\\0&0&0\end{bmatrix}.\tag{4}
$$

The second output is $2h_1+5h_3$. Reversing the roles of the selectors transposes this operator and changes the direction of communication.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Message width | information per edge | lossy aggregation | large buffers |

**Strength.** Supports rich edge features.

**Limitation.** Summation can merge distinct neighborhoods.

**Time and space.** For $E$ edges with per-message cost $C$ and width $h$, messages take $O(EC)$ work and up to $O(Eh)$ memory.

## 6. Experiment

Construct edge-specific messages using three capacities. Verify edge-order invariance and inspect how one destination changes.

<details>
<summary>Interpret the result</summary>

Only the receiver of the perturbed edge should change after a single linear aggregation.

</details>

## 7. Problem set

1. What does backpropagation do through a scatter sum?
2. Find entry $(1,1)$ of **Node sums** by pairing the first row of **Target transpose** with the first column of **Edge messages**. Predict the output shape first.
3. Construct edge-specific messages using three capacities. Verify edge-order invariance and inspect how one destination changes.

[Work through the calculations](../notebooks/49_mpnn.ipynb) · [GraphSAGE](../notes/48_graphsage.md) · [GIN](../notes/50_gin.md)

Further reading · [Research paper · arXiv 1704.01212](https://arxiv.org/abs/1704.01212)
