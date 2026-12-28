# 10.5d · NeuroLKH · Learned Guidance for Tour Search

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/27_neurolkh.md) · [Lecture](../lectures/27_neurolkh.md) · [Notebook](../notebooks/27_neurolkh.ipynb)

**Syllabus coverage.** NeuroLKH

## 1. Can a neural network help a local-search solver decide where to look?

A traveling salesperson tour visits every city once and returns to its start. NeuroLKH uses a sparse graph network to score promising edges and predict node penalties. The Lin–Kernighan–Helsgaun heuristic still searches for improved tours through edge exchanges.

![NeuroLKH · Learned Guidance for Tour Search · A perimeter tour on a square avoids the long diagonals. Restricting proposals can save work but a missing useful edge can prevent improvement.](../diagrams/27_neurolkh.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $D$ | n by n symmetric route costs |
| $\pi$ | column of n node penalties |
| $D'$ | adjusted costs on eligible edges |
| $T$ | tour or relaxed edge set |
| $d_i(T)$ | degree at i |
| $s_{ij}$ | predicted edge inclusion score |

$$
D'=D+\pi\mathbf1^\top+\mathbf1\pi^\top,\qquad C'(T)=\sum_{(i,j)\in T}D'_{ij}=C(T)+\sum_i d_i(T)\pi_i\tag{1}
$$

Here C sums original edge costs. Every tour has degree two at each city, so every complete tour gets the same offset. Partial exchanges and relaxed structures can have other degrees. For a fixed root, a minimum one-tree uses a minimum spanning tree on the other vertices plus the two cheapest distinct incident root edges, all under adjusted costs. These choices minimize separate additive terms.

$$
B(\pi)=\min_{T\in\mathcal T_1}C'(T)-2\mathbf1^\top\pi,\qquad g_i=d_i(T_{\min})-2\tag{2}
$$

Deleting the root of a tour leaves a spanning path, so the full one-tree family $\mathcal T_1$ contains every tour. The correction exactly cancels the penalty on tours. Thus $B(\pi)$ is at most the optimal tour cost. Minimizing over a restricted candidate list may lose this guarantee.

Each corrected one-tree cost $C(T)+(d(T)-2\mathbf1)^\top\pi$ is affine in $\pi$. Their pointwise minimum is concave. For any minimizing tree at $\pi$, evaluating that same tree at $\pi+\delta$ bounds the new minimum above by $B(\pi)+g^\top\delta$. This is the supergradient inequality, including at ties. NeuroLKH learns penalties with a degree-based training signal and learns edge scores from reference tours. Candidate lists prioritize high scores during search. Always check connectivity as well as degrees.

## 3. A worked example

Multiply **Edge incidence** by **Node penalties**. Predict the shape of **Edge adjustments** and compute its top-left entry.

![Edge incidence times Node penalties gives Edge adjustments](../diagrams/matrix/27_neurolkh.svg)

$$
\begin{bmatrix}1&1&0&0\\0&1&1&0\\0&0&1&1\\1&0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-2\\0\\3\end{bmatrix}=\begin{bmatrix}-1\\-2\\3\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(-2) + (0)(0) + (0)(3)=-1$. The four edge adjustments sum to four. Every tour on these vertices has this same adjustment, twice the sum of node penalties. A partial path need not.

### Why increase a penalty at a high-degree city?

In a separate instance with at least five cities, fix a minimizing one-tree and perturb the penalty of a city of degree four by a small positive amount x. Its adjusted cost increases by four x and the correction subtracts two x.

$$
\Delta[C'(T)-2\mathbf1^\top\pi]=4x-2x=2x\tag{4}
$$

This tree becomes less competitive relative to lower-degree alternatives. The minimizing tree may change, so a large step need not improve the bound.

## 4. Why can a degree-two solution be invalid?

Two disjoint cycles satisfy all degree constraints but do not visit the whole graph in one tour. Require connectivity.

### Can an edge with low probability be required by the best tour?

Yes. A locally unlikely bridge can be important globally. Measure candidate recall against reference edges and vary the budget.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Candidate count | edges considered per city | search misses exchanges | search slows |

**Strength.** Learned guidance can reuse a strong classical solver.

**Assumptions and limitations.** Reference tours can be imperfect. Local improvement does not certify optimality.

**Time and space.** Storing k candidate edges per city costs $O(nk)$. A dense one-tree can be computed in $O(n^2)$ work. Total local-search time depends on the exchange budget.

## 6. Experiment

Enumerate the tiny four-city instance to check the constant-offset identity. Contrast with partial paths. This isolates the penalty mechanism without an external solver.

<details>
<summary>Worked solution</summary>

Every full tour must have adjustment four. Removing the closing edge reveals variation.

</details>

## 7. Problem set

1. Why can a degree-two solution be invalid?
2. Can an edge with low probability be required by the best tour?
3. Enumerate the tiny four-city instance to check the constant-offset identity. Contrast with partial paths. This isolates the penalty mechanism without an external solver.

[Open the problem set](../notebooks/27_neurolkh.ipynb) · [Attention Model for Vehicle Routing](../notes/25_attention_vrp.md) · [POMO · Policy Optimization with Multiple Optima](../notes/26_pomo.md)

Further reading · [NeuroLKH](https://arxiv.org/abs/2110.07983)
