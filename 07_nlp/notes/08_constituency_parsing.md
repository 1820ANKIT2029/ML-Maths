# 07.1h · Constituency Parsing

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/08_constituency_parsing.md) · [Lecture](../lectures/08_constituency_parsing.md) · [Notebook](../notebooks/08_constituency_parsing.ipynb)

### 1. The Big Picture (What & Why)

**Which words form a phrase together?**

A constituency tree nests spans such as a noun phrase inside a sentence. A probabilistic grammar assigns a probability to each expansion. A chart reuses solutions for shorter spans.

### 2. How It Works (Intuition & Algorithm)

~~~text
lexical entries
   |
   +--> short spans
   |
   +--> binary splits
   |
   +--> best parse
~~~

Start with lexical spans. Increase the width one token at a time, try each internal division and combine only grammar-compatible children. Recover a tree by following the saved splits.

### 3. Visual / Diagram

![lexical entries → short spans → binary splits → best parse](../diagrams/08_constituency_parsing.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $i,j$ | span boundaries with j excluded |
| $A,B,C$ | grammar categories |
| $r_{ABC}$ | probability of A expanding to B C |
| $V_{ijA}$ | best subtree probability |
| $k$ | split point |
| $I_{ijA}$ | total probability of subtrees spanning i to j exclusive with parent A |

$$
V_{ijA}=\max_{i<k<j,B,C}r_{ABC}V_{ikB}V_{kjC}\tag{1}
$$

Initialize single-word spans with lexical probabilities. For each wider span every binary tree chooses a rule and split. Fixing those choices makes the two child subtrees independent. Maximizing them separately yields the recurrence.

$$
I_{ijA}=\sum_{i<k<j,B,C}r_{ABC}I_{ikB}I_{kjC}\tag{2}
$$

The inside table $I$ instead sums every derivation. For one parent at one split, collect left and right inside values in columns $l,r$ and rule probabilities in $R$. Its contribution is $l^\top Rr$. Store maximizing splits to reconstruct a best tree.

#### Worked example

Use **Left weights** as the left matrix and **Rule probabilities** as the right. Predict the shape of **Right coefficients** and compute the top-left entry.

![Left weights times Rule probabilities gives Right coefficients](../diagrams/matrix/08_constituency_parsing.svg)

$$
\begin{bmatrix}3/5&2/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&1/10\\1/5&1/5\end{bmatrix}=\begin{bmatrix}19/50&7/50\end{bmatrix}\tag{3}
$$

The first entry is $(3/5)(1/2) + (2/5)(1/5)=19/50$. The coefficients are 0.38 and 0.14. With right weights $(0.5,0.5)$ the sum is 0.26. This matrix product adds alternatives rather than selecting a best tree.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Chart beam | states retained | best tree pruned | large chart |

**Strength.** Dynamic programming shares overlapping subproblems.

**Assumptions and limitations.** The recurrence assumes binary rules and no empty spans. Use log scores for long inputs.

**Time and space.** For $R_b$ binary rules and $K$ categories, time is $O(T^3R_b)$ and chart space $O(T^2K)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** At one split vary the right-child distribution. Compare the inside sum to the largest individual rule contribution.

**Sanity check.** The sum should equal 0.26 at equal right weights and dominate the best single contribution.

[Open the problem set](../notebooks/08_constituency_parsing.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can the best parse probability equal the inside probability?**

<details>
<summary>Worked answer</summary>

All nonnegative alternatives contribute to the sum. Equality holds only if every alternative beyond the maximum has zero mass, counting complete derivations.

</details>

**Related topics.** [Dependency Parsing](../notes/07_dependency_parsing.md) · [N-grams](../notes/11_ngrams.md)

Further reading · [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)
