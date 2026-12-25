# Graph machine learning revision guide

[Module 10](README.md) · [Worked graph](#one-graph-three-calculations) · [Evaluation](#evaluation) · [Practice](#practice)

## Notation

Let $G=(V,E)$ have n vertices and m edges. A **walk** may repeat vertices. A **simple path** has no repeated vertices. A **cycle** closes a path by returning to its starting vertex. A **neighborhood** is the set of adjacent vertices under a specified edge direction.

| Symbol | Meaning |
|---|---|
| $A\in\mathbb R^{n\times n}$ | Adjacency matrix. A nonzero entry records an edge or its weight. |
| $D=\operatorname{diag}(A\mathbf1)$ | Diagonal matrix of row sums. For an unweighted graph without loops these are row degrees. |
| $X\in\mathbb R^{n\times p}$ | Input node attributes, with p measured features per vertex |
| $H\in\mathbb R^{n\times d}$ | Hidden states, one row per vertex. The column $h_i$ is the transpose of row i. |
| $W\in\mathbb R^{d\times k}$ | A learned projection from d channels to k channels |
| $P$ | A transition matrix for walks or a permutation matrix for relabeling, specified locally |
| $I,\mathbf1,e_i$ | Identity matrix, vector of ones and unit coordinate vector |
| $M^\top,\overline M$ | Transpose and elementwise complex conjugate |
| $\odot,[X\;Y]$ | Elementwise multiplication and horizontal concatenation |
| $\sigma$ | Sigmoid $1/(1+\exp(-x))$ for binary scores, or a specified activation in a network layer |
| $\theta,\eta,\nabla_\theta L$ | Model parameters, step size and gradient of loss L with respect to the parameters |
| $\lVert X\rVert_F^2,\operatorname{tr}(X)$ | Sum of squared entries, and sum of diagonal entries for square X |
| $[x]_+,\mathbf1[B]$ | Positive part $\max(x,0)$ and indicator of condition B |
| $(h,r,t)$ | Head entity, relation and tail entity of a knowledge graph triple |
| $E[\cdot],\Pr(\cdot)$ | Expectation and probability. The symbol E can also denote the edge set or an embedding table in context. |

**Direction matters.** The random walk convention records $i\to j$ in $A_{ij}$. Row i of $AX$ therefore sums the features of outgoing neighbors of i. To aggregate messages arriving at i, use $A^\top X$ in that convention. The [R-GCN lesson](notes/14_rgcn.md) defines each relation matrix with receivers in rows from the start. On undirected graphs both conventions agree.

**Reading the diagrams.** The graph illustration explains the operation. The numerical example may use a smaller graph to keep the calculation visible. In a matrix product, teal selects the first row, amber selects the first column and navy highlights their dot product.

## One graph, three calculations

Consider an undirected path with a single feature per node.

~~~text
      A -------- B -------- C
x     2          4          8
deg   1          2          1
~~~

$$
A=\begin{bmatrix}0&1&0\\1&0&1\\0&1&0\end{bmatrix},
\quad D=\begin{bmatrix}1&0&0\\0&2&0\\0&0&1\end{bmatrix},
\quad X=\begin{bmatrix}2\\4\\8\end{bmatrix}.
$$

### 1. Where can a walk go?

Choose a neighbor uniformly. Every row of $P=D^{-1}A$ sums to one.

$$
P=\begin{bmatrix}0&1&0\\1/2&0&1/2\\0&1&0\end{bmatrix},
\quad P^2=\begin{bmatrix}1/2&0&1/2\\0&1&0\\1/2&0&1/2\end{bmatrix}.
$$

From A, the only first step is B. The second step reaches A or C with equal probability. More generally, $(A^k)_{ij}$ counts length-k walks for a binary adjacency, whereas $(P^k)_{ij}$ weights each route by the product of step probabilities.

### 2. What will one message-passing layer produce?

Compare sums and means. The middle node receives features two and eight.

$$
AX=\begin{bmatrix}4\\10\\4\end{bmatrix},\qquad
PX=\begin{bmatrix}4\\5\\4\end{bmatrix}.
$$

Sum aggregation retains information about neighborhood size. A mean can be interpreted as the expected feature after one random walk step. Neither of these updates includes the center's own value unless a self message is added.

A GCN often adds self-loops and normalizes symmetrically. Define $\tilde A=A+I$ and $\tilde D=\operatorname{diag}(\tilde A\mathbf1)$.

$$
S=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}
=\begin{bmatrix}1/2&1/\sqrt6&0\\1/\sqrt6&1/3&1/\sqrt6\\0&1/\sqrt6&1/2\end{bmatrix}.
$$

The middle feature is now $10/\sqrt6+4/3\approx5.416$. S is symmetric, but its rows need not sum to one. Using S as a transition matrix without checking its row sums would be a mistake.

### 3. What can the prediction head see?

Use $H=PX$ with one feature. A node head at B sees five. A dot-product link score between A and C is $4\cdot4=16$. A graph sum returns 13 and a graph mean returns $13/3$. These quantities need different targets and different metrics. A raw score of 16 is not a probability.

If $\Pi$ is a permutation matrix, reindex the data and the edges together. For a layer with shared weights and pointwise activation f,

$$
f((\Pi S\Pi^\top)(\Pi X)W)=\Pi f(SXW),\qquad
\mathbf1^\top\Pi H=\mathbf1^\top H.
$$

The first equation is **equivariance**. Node outputs follow their nodes when the order changes. The second is **invariance**. A graph sum stays fixed.

## A gradient worth deriving

Suppose a node has two candidate contexts with logits $z=(\log 3,0)^\top$. For target class c, define $p_j=\exp(z_j)/\sum_k\exp(z_k)$. The log loss is

$$
L=-\log p_c=-z_c+\log\sum_k\exp(z_k),\quad
\frac{\partial L}{\partial z_j}=p_j-\mathbf1[j=c].
$$

The probabilities are $(0.75,0.25)$. If the correct class is the second, the logit gradient is $(0.75,-0.75)$. A descent step lowers the first logit and raises the second. This calculation appears in [DeepWalk](notes/01_deepwalk.md), [node classification](notes/08_graph_tasks.md) and [pointer networks](notes/24_pointer_networks.md). Their candidate sets differ.

For a matrix of selected features H and class weights W, the logits are $Z=HW$. Each weight contributes to all rows through its feature column. With one-hot target rows Y, probability rows P and b training examples,

$$
\nabla_W L_{\rm mean}=\frac1bH^\top(P-Y),\qquad W_{\rm new}=W-\eta\nabla_W L_{\rm mean}.
$$

**Shape check.** H has shape $b\times d$ and the residual has shape $b\times k$. The result has the same $d\times k$ shape as W. Backpropagating through a graph layer also sends information along edges via the transpose of the aggregation operator.

## Evaluation

| Task | Decide before training | Inspect after fitting |
|---|---|---|
| Transductive node labels | Which graph and features are visible? Hide evaluation labels. | Accuracy or macro F1 by class and degree |
| Inductive prediction | Which nodes, graphs or future dates are unseen? Rebuild training neighborhoods. | Performance on the unseen population |
| Link prediction | Split positive links before walks and aggregation. Remove reverse copies where required. | Average precision or ranking among stated candidates |
| Knowledge graph completion | Choose head and tail corruptions, relation mappings and the known-fact filter. | Filtered MRR, Hits at K and tie policy |
| Graph classification | Group duplicates or related graphs before splitting. | Per-graph metrics on independent groups |
| Graph generation | Hold out graphs, accounting for relabelings and duplicates. | Validity, uniqueness, novelty and structural distributions |
| Route optimization | Fix instance distribution, capacity rules and time budget. | Feasibility first, then route cost and computation time |
| Boolean constraints | Separate formula families and define the requested output. | Verify proposed assignments against all clauses |

### A leakage check for link prediction

Imagine withholding the undirected edge A–C of a triangle. The permitted training graph becomes the path above. Generating random walks on the triangle before deleting the edge from the labelled pairs leaves traces of the answer in the representations. Split first, then compute degrees, random walks, graph statistics and embeddings on the permitted graph. At test time A and C may still be two hops apart. That is legitimate evidence.

### A ranking check

For a tail query, suppose the target scores 0.8, another known answer scores 0.9 and an unknown candidate scores 0.7. Raw rank is two. Filtered rank is one after excluding the competing known answer. Keep the target itself. For Q queries with ranks $r_q$,

$$
\mathrm{MRR}=\frac1Q\sum_{q=1}^Q\frac1{r_q},\qquad
\mathrm{Hits@K}=\frac1Q\sum_{q=1}^Q\mathbf1[r_q\le K].
$$

Ranks one, two and four give MRR $7/12$ and Hits at two $2/3$. A sampled candidate list can make ranks look better. Record how the candidates were constructed before comparing results.

## Practice

1. Which two vertices of the path become indistinguishable after one mean-only update? Would concatenating the center feature help?
2. A relation must assign different scores to (A, r, B) and (B, r, A). Which property of DistMult rules this out?
3. A vehicle has remaining capacity three and the only pending customer demands four. What action is needed if the full capacity is five?
4. A graph generator produces a valid graph on every draw, but all draws are identical. Which two metrics tell different stories?

<details>
<summary>Worked answers</summary>

1. A and C each see B's value four. Retaining their center features distinguishes (2,4) from (8,4).
2. The relation matrix is diagonal and symmetric. Swapping endpoints leaves the bilinear score unchanged. [ComplEx](notes/12_complex.md) provides an antisymmetric term.
3. Return to the depot to refill. Serving the customer now would violate the constraint. See [vehicle routing](notes/25_attention_vrp.md).
4. Validity is perfect while there is only one distinct sample. Report the fraction of unique graphs after accounting for relabelings.

</details>

Further reading · [Graph convolution](https://arxiv.org/abs/1609.02907) · [Inductive aggregation](https://arxiv.org/abs/1706.02216) · [Open Graph Benchmark](https://arxiv.org/abs/2005.00687) · [Ranking evaluation](https://pykeen.readthedocs.io/en/stable/tutorial/understanding_evaluation.html)
