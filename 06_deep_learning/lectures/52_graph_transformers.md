# 06.7g · Graph Transformers

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/52_graph_transformers.md) · [Full lecture](../lectures/52_graph_transformers.md) · [Problem set](../notebooks/52_graph_transformers.ipynb)

**Syllabus coverage.** Graph Transformers (GT, Graphormer, GPS)

## 1. How does a transformer know that two nodes are neighbors?

A list of node embeddings can describe many different graphs. Without structural information a global attention layer sees only the list.

Graph transformers combine content-based attention with graph structure through edge features, distance biases or local message passing.

![node embeddings → structural scores → attention weights → graph representation](../diagrams/52_graph_transformers.svg)

## 2. Mathematical formulation

Build a pairwise bias table from graph structure. Add it to content scores and normalize within each query row.

| Symbol | Meaning and shape |
|---|---|
| $Q,K,V$ | node query key and value rows |
| $D$ | shortest-path lengths |
| $b$ | learned distance lookup |
| $d$ | key width |
| $S,B$ | score and structural bias matrices |

$$
S=QK^\top/\sqrt d+B,\qquad B_{ij}=b(D_{ij})\tag{1}
$$

A local graph transformer can block nonedges. Graphormer uses structural information including degree and path-based biases. GPS combines local message passing and global attention with feature mixing.

$$
H'=\operatorname{softmax}_{\rm row}(S)V\tag{2}
$$

If node rows are permuted by $P$, transform $B$ to $PBP^\top$. Row softmax commutes with the joint relabeling because its denominator sums the same entries in a different order. Multiplying by the permuted values gives $P\operatorname{softmax}_{\rm row}(S)P^\top PV=PH'$. Distances between disconnected nodes require a separate convention.

**Key assumptions.** A node relabeling must carry along distances, edge features and masks. Each receiver needs at least one allowed source.

#### Where does graph structure enter?

A local graph transformer can mask all non-neighbors. **Graphormer** adds degree information, shortest-path bias and edge encodings so even distant pairs can interact. **GPS** combines local message passing with a global mixing branch and positional or structural features. An isolated node needs a valid attention row, often provided by a self-loop. With identical input rows and identical values, changing only the attention weights cannot distinguish nodes because each row still averages the same vector.

## 3. A worked example

Find entry $(1,1)$ of **Local messages** by pairing the first row of **Structural weights** with the first column of **Signal**. Predict the output shape first.

![Structural weights times Signal gives Local messages.](../diagrams/matrix/52_graph_transformers.svg)

$$
\begin{bmatrix}1/2&1/2&0\\1/4&1/2&1/4\\0&1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\\0\end{bmatrix}=\begin{bmatrix}1/2\\1/4\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (1/2)(0) + (0)(0)=1/2$. The third node receives no signal in one strictly local step. A finite global distance bias could give it positive weight.

## 4. What goes wrong if we reorder features without reordering the distance matrix?

The same feature pair acquires a different structural bias. The resulting score matrix generally fails to equal $PSP^\top$, so relabeling changes the graph computation.

### Can graph distance outweigh content?

A near node has content score 0 and distance 1. A far node has score 2 and distance 4. Use bias $b(d)=-\alpha d$.

$$
s_{\rm near}-s_{\rm far}=-\alpha-(2-4\alpha)=3\alpha-2.\tag{4}
$$

The near node receives more attention exactly when $\alpha>2/3$. This comparison is independent of the remaining keys because their normalizer cancels.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Distance penalty | preference for local nodes | weak structural signal | distant nodes excluded |

**Strength.** Global interactions shorten communication paths.

**Limitation.** All-pairs distances may dominate preprocessing.

**Time and space.** Dense attention needs $O(n^2d)$ work and $O(n^2)$ structural storage before projections.

## 6. Experiment

Test equivariance under correct and incorrect relabeling as distance bias grows.

<details>
<summary>Interpret the result</summary>

The incorrect variant may still agree at zero bias because it ignores structure entirely.

</details>

## 7. Problem set

1. What goes wrong if we reorder features without reordering the distance matrix?
2. Find entry $(1,1)$ of **Local messages** by pairing the first row of **Structural weights** with the first column of **Signal**. Predict the output shape first.
3. Test equivariance under correct and incorrect relabeling as distance bias grows.

[Work through the calculations](../notebooks/52_graph_transformers.ipynb) · [Attention Mechanisms](../notes/33_attention.md) · [GAT / GATv2](../notes/47_gat.md)

Further reading · [Research paper · arXiv 2205.12454](https://arxiv.org/abs/2205.12454)
