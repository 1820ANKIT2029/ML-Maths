# 10.5e · GNNs for Boolean Satisfiability

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/28_gnn_sat.md) · [Lecture](../lectures/28_gnn_sat.md) · [Notebook](../notebooks/28_gnn_sat.ipynb)

### 1. The Big Picture (What & Why)

**Can a network learn whether a set of logical constraints can all hold together?**

A Boolean formula in conjunctive normal form requires every clause to have at least one true literal. A literal is a variable or its negation. NeuroSAT represents clauses and literals as a bipartite graph and learns from a single satisfiable or unsatisfiable label for the whole instance.

### 2. How It Works (Intuition & Algorithm)

~~~text
Connect each clause to its literals
      |
      v
Alternate literal and clause messages with complement information
      |
      v
Pool votes and check any proposed assignment against every clause
~~~

### 3. Visual / Diagram

![GNNs for Boolean Satisfiability · C1 asks for x or y. C2 asks for the negation of x. Setting x false and y true satisfies both clauses. Unused literals are omitted here.](../diagrams/28_gnn_sat.svg)

C1 asks for x or y. C2 asks for the negation of x. Setting x false and y true satisfies both clauses. Unused literals are omitted here.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $M$ | m clauses by 2n literal incidence matrix |
| $F$ | permutation exchanging each literal with its negation |
| $L,C$ | literal and clause state rows of width d |
| $f,g$ | learned message maps |
| $U,V$ | shared recurrent updates |

$$
C'=U(C,Mf(L)),\qquad L'=V(L,[M^\top g(C')\;\;FL])\tag{1}
$$

An incidence entry is one when a literal occurs in a clause. Multiplication by M sums literal messages at clauses. Its transpose returns clause evidence to literals. F exchanges the positive and negative slots of each variable, with $F^2=I$. Brackets concatenate feature columns. Repeat the two updates for a fixed number of rounds.

$$
s=\frac1{2n}\sum_j v(L_j),\quad \mathcal L=\log(1+e^s)-ys,\qquad Ma\ge\mathbf1,\quad a+Fa=\mathbf1\tag{2}
$$

The vote network v produces one logit per literal and y is the satisfiability label. Backpropagate binary cross-entropy through the rounds. For a proposed binary literal truth vector a, the two constraints on the right verify clause coverage and complement consistency. A classifier probability cannot certify unsatisfiability.

#### Worked example

Multiply **Clause incidence** by **Literal truth**. Predict the shape of **True counts** and compute its top-left entry.

![Clause incidence times Literal truth gives True counts](../diagrams/matrix/28_gnn_sat.svg)

$$
\begin{bmatrix}1&0&1&0\\0&1&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\1\\1\\0\end{bmatrix}=\begin{bmatrix}1\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0) + (0)(1) + (1)(1) + (0)(0)=1$. Literal order is x, its negation, y and its negation. Both counts are one. Flipping x to true would leave the second clause uncovered, even though the first would have two true literals.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Message rounds | propagation distance | misses distant constraints | extra runtime and mixing |

**Strength.** A shared network handles different numbers of clauses and variables.

**Assumptions and limitations.** Repeated patterns can be indistinguishable. A predicted label provides no proof and a proposed assignment requires checking.

**Time and space.** For m clauses, n variables and e incidences, one round costs $O(ed+(m+n)d^2)$ with dense updates. Sparse state uses $O(e+(m+n)d)$ storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Inspect all four assignments of the two-variable example. Compare the true counts with a round of simple incidence aggregation and complement exchange.

**Sanity check.** Exactly one assignment satisfies both original clauses. Adding the unit clause x leaves no assignment that satisfies all three.

[Open the problem set](../notebooks/28_gnn_sat.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does complement messaging enforce consistent decisions?**

<details>
<summary>Worked solution</summary>

It conveys information to the other literal. Only a checked binary assignment enforces exactly one true literal per variable.

</details>

**Related topics.** [Graph Neural Network Families](../notes/07_gnn_families.md) · [NeuroLKH · Learned Guidance for Tour Search](../notes/27_neurolkh.md)

Further reading · [NeuroSAT](https://arxiv.org/abs/1802.03685) · [MPNN](https://arxiv.org/abs/1704.01212)
