# 10.1b · node2vec

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_node2vec.md) · [Lecture](../lectures/02_node2vec.md) · [Notebook](../notebooks/02_node2vec.ipynb)

**Syllabus coverage.** Node2Vec

## 1. How can a walk choose between revisiting a neighborhood and exploring farther away?

node2vec remembers the previous vertex. At a junction the route taken to arrive affects the next choice. This lets the training corpus emphasize local communities or broader structural patterns before fitting a skip-gram model.

![node2vec · After T to V, returning to T has bias 1/p. U also touches T and keeps weight one. X is two hops from T and gets bias 1/q.](../diagrams/02_node2vec.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $t,v,x$ | previous node current node and next candidate |
| $a_{vx}$ | positive edge weight |
| $d(t,x)$ | unweighted shortest distance |
| $p,q$ | positive return and exploration parameters |
| $R$ | transition matrix over directed edges |
| $N(v)$ | neighbors of v |

$$
\alpha(t,x)=\begin{cases}1/p&d(t,x)=0\\1&d(t,x)=1\\1/q&d(t,x)=2\end{cases},\qquad R_{(t,v),(v,x)}=\frac{a_{vx}\alpha(t,x)}{\sum_{z\in N(v)}a_{vz}\alpha(t,z)}\tag{1}
$$

On a simple undirected graph a candidate lies at most two hops from t via v. Other entries of R are zero. A node sequence with second-order dependence is a first-order chain on directed edges. Lowering p encourages reversal. Lowering q favors outward moves when they exist.

$$
\pi_{k+1}=\pi_kR,\qquad L=-\sum_{(i,j)\in\mathcal C}\log\frac{\exp(u_i^\top v_j)}{\sum_z\exp(u_i^\top v_z)}\tag{2}
$$

The row vector $\pi_k$ holds edge-state probabilities. For sampled center-context pairs $\mathcal C$, update center vectors $u_i$ and context vectors $v_j$ by stochastic gradients. Negative sampling replaces the displayed full classification objective with a binary surrogate.

## 3. A worked example

Multiply **Edge weights** by **Bias factors**. Predict the shape of **Unnormalized weights** and compute its top-left entry.

![Edge weights times Bias factors gives Unnormalized weights](../diagrams/matrix/02_node2vec.svg)

$$
\begin{bmatrix}1&0&0\\0&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1\\2\end{bmatrix}=\begin{bmatrix}1/2\\1\\2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/2) + (0)(1) + (0)(2)=1/2$. With unit edges, p equal to two and q equal to one half, the sum is 3.5. Dividing gives probabilities 1/7, 2/7 and 4/7 for return, shared neighbor and outward move.

### Can p and q be identified separately on a tree?

At an internal vertex with k unit-weight neighbors, all alternatives to reversal are two hops from the prior vertex. Sum their weights and normalize.

$$
P(\mathrm{return})=\frac{1/p}{1/p+(k-1)/q}=\frac{q}{q+(k-1)p}\tag{4}
$$

Multiplying both parameters by ten leaves the transition distribution unchanged on this tree. A shared neighbor with unit bias can break this symmetry.

## 4. When is the walk unbiased?

With p and q both one, the next step is proportional to the original edge weights for every arriving edge.

### How should a walk start?

There is no previous vertex on the first step. Sample proportionally to the unmodified outgoing weights.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Exploration q | relative weight of distant moves | escapes local groups | stays near the previous node |

**Strength.** One sampler supports multiple neighborhood definitions.

**Assumptions and limitations.** A triangle has no distance-two candidate. Small q cannot force exploration there.

**Time and space.** Precomputed transition tables on undirected graphs use $O(\sum_v d_v^2)$ entries for degrees $d_v$. Alias sampling can then draw each step in constant time.

## 6. Experiment

Hold p fixed and vary q at the illustrated junction. Calculate all three probabilities.

<details>
<summary>Worked solution</summary>

The outward probability must decrease as q grows. Each row must sum to one.

</details>

## 7. Problem set

1. When is the walk unbiased?
2. How should a walk start?
3. Hold p fixed and vary q at the illustrated junction. Calculate all three probabilities.

[Open the problem set](../notebooks/02_node2vec.ipynb) · [DeepWalk](../notes/01_deepwalk.md) · [metapath2vec](../notes/05_metapath2vec.md)

Further reading · [node2vec](https://arxiv.org/abs/1607.00653) · [DeepWalk](https://arxiv.org/abs/1403.6652)
