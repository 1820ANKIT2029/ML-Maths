# 10.1e · metapath2vec

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/05_metapath2vec.md) · [Lecture](../lectures/05_metapath2vec.md) · [Notebook](../notebooks/05_metapath2vec.ipynb)

**Syllabus coverage.** Metapath2Vec

## 1. What makes an author similar to another author in a graph containing many kinds of nodes?

A coauthor and a researcher publishing at the same venue are similar in different ways. A metapath specifies the sequence of types a walk should visit. The resulting contexts encode a chosen meaning of similarity.

![metapath2vec · Author, paper, venue, paper, author. Ada and Bo may appear together even if they have never coauthored a paper.](../diagrams/05_metapath2vec.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $A_{ab}$ | adjacency block from type a to b |
| $D_{ab}$ | diagonal row sums of that block |
| $P_{ab}$ | typed transition |
| $U,V$ | source and context embeddings |
| $\mathcal V_b$ | nodes of type b |
| $\mathcal C$ | observed context pairs |

$$
P_{ab}=D_{ab}^{-1}A_{ab},\qquad P_{APA}=P_{AP}P_{PA}\tag{1}
$$

For incidence matrix $H$, write $d_i=\sum_s H_{is}$ and $m_s=\sum_i H_{is}$. Conditioning on the intermediate paper gives $(P_{APA})_{ij}=\sum_s (H_{is}/d_i)(H_{js}/m_s)$. Each paper's contribution is divided by its number of authors. This formula assumes positive degrees for the source and each reachable paper. If a required type is absent, a zero transition row models stopping. The product can then have row sum below one, equal to the chance of completing the path. A restart needs its own transition rule. In the illustrated longer path insert the two transitions between paper and venue before returning to an author.

$$
L=-\sum_{(i,j)\in\mathcal C}\log\frac{\exp(u_i^\top v_j)}{\sum_{k\in\mathcal V_{b(j)}}\exp(u_i^\top v_k)}\tag{2}
$$

Here $u_i,v_j$ are embedding columns and $b(j)$ is the context type. The displayed type-specific normalization describes metapath2vec++. The basic model uses a common context vocabulary. Sampled updates in the typed version contrast the true context with alternatives of its type.

## 3. A worked example

Multiply **Author to paper** by **Paper to author**. Predict the shape of **Author to author** and compute its top-left entry.

![Author to paper times Paper to author gives Author to author](../diagrams/matrix/05_metapath2vec.svg)

$$
\begin{bmatrix}1&0\\1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&1/2\\0&1\end{bmatrix}=\begin{bmatrix}1/2&1/2\\1/4&3/4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/2) + (0)(0)=1/2$. Author one has a single joint paper. Author two also has a solo paper, making the return probability to author two three quarters. Row normalization at each hop matters.

### Does normalizing after multiplication give the same answer?

Let the incidence rows be (1,0) and (1,1). Count all length-two paths before normalizing the final rows.

$$
HH^\top=\begin{bmatrix}1&1\\1&2\end{bmatrix},\qquad P_{\rm count}=\begin{bmatrix}1/2&1/2\\1/3&2/3\end{bmatrix}\tag{4}
$$

The second return probability is two thirds instead of three quarters. A joint paper contributes two raw continuations and a solo paper only one. A typed walk chooses the paper before choosing its author.

## 4. Why avoid negatives of arbitrary types?

A classifier could learn that the answer must be an author without learning which author is likely.

### What changes if we forbid returning to the start?

A solo paper becomes a dead end. Renormalize over eligible continuations or restart explicitly.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Metapath length | semantic reach | misses indirect roles | few complete walks |

**Strength.** Type constraints can isolate a useful relation.

**Assumptions and limitations.** A chosen path can exclude whole groups. Count how many nodes produce complete paths.

**Time and space.** With indexed typed lists, M sampled pairs and k negatives require $O(M(k+1)d)$ update time and $O(nd)$ embedding storage.

## 6. Experiment

Compare normalizing every step with normalizing the final path counts for the same bipartite graph.

<details>
<summary>Worked solution</summary>

The second author's probabilities differ. Both constructions must have unit row sums.

</details>

## 7. Problem set

1. Why avoid negatives of arbitrary types?
2. What changes if we forbid returning to the start?
3. Compare normalizing every step with normalizing the final path counts for the same bipartite graph.

[Open the problem set](../notebooks/05_metapath2vec.ipynb) · [DeepWalk](../notes/01_deepwalk.md) · [Relational Graph Convolutional Networks](../notes/14_rgcn.md)

Further reading · [metapath2vec](https://www3.nd.edu/~dial/publications/dong2017metapath2vec.pdf) · [DeepWalk](https://arxiv.org/abs/1403.6652)
