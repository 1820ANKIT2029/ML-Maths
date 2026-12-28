# 04.5.c · Eclat

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/39_eclat.ipynb)

## 1. When is it cheaper to remember the exceptions?

Nearly every buyer of a camera also buys storage. Storing the full list of buyers again for the extended itemset repeats most of the identifiers.

Eclat stores the transaction identifiers containing each item and intersects those sets.

```text
T(A)     {1,2,4}
T(B)     {1,3,4}
common   {1,  4}    support = 2/4
```

## 2. Mathematical formulation

Each of $n$ records has a row in a binary incidence matrix $X$ with $d$ item columns. $X_{ij}=1$ means item $j$ occurs in record $i$.

| Symbol | Meaning and dimensions |
|---|---|
| $T_j$ | Transaction IDs containing item $j$ |
| $T_A$ | IDs containing every item in $A$ |
| $s_A$ | Binary mask corresponding to $T_A$ |
| $m$ | Minimum number of matching baskets |

$$
T_{A\cup\{b\}}=T_A\cap T_b\qquad\tag{1}
$$

For candidate $A$ with extension $b$, $s_A$ and $X_{:b}$ are both columns of length $n$. Their product is nonzero only at shared transaction IDs. The threshold $m$ is a raw count, so a fractional support target $\tau$ gives $m=\lceil n\tau\rceil$.

$$
|T_{A\cup\{b\}}|=s_A^\top X_{:b}\ge m\qquad\tag{2}
$$

Intersection equals an elementwise AND. For binary values this is a product, so the dot product counts common ones. Multiplying $X^\top s_A$ scores all possible single extensions. Only extend items after the last one in a fixed order to prevent duplicates. Each deeper intersection is a subset of its parent.

## 3. The difference set identity

Let $T_A$ be identifiers for transactions containing $A$. For extension $b$ let $D_b=T_A\setminus T_b$. The surviving identifiers and exceptions partition the parent set. For two extensions, both exception sets must use the same parent. By De Morgan's law $T_A\cap T_b\cap T_c=T_A\setminus(D_b\cup D_c)$. Taking sizes gives

$$
|T_{A\cup\{b\}}|=|T_A|-|D_b|,\qquad |T_{A\cup\{b,c\}}|=|T_A|-|D_b\cup D_c|.\qquad\tag{3}
$$

Subtracting both sizes separately would remove shared exceptions twice. Difference sets save storage when the extension retains most parent rows.

## 4. A worked example

![Vertical items multiplied by Prefix mask gives Intersection sizes.](../diagrams/39_eclat.svg)

Find entry $(1,1)$ of **Intersection sizes**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1&0&1\\1&0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\\0\\1\end{bmatrix}=\begin{bmatrix}2\\2\end{bmatrix}\qquad\tag{4}
$$

The prefix is present in rows 1 and 4. Both item lists include those records, so both intersections have size 2. Either item passes a minimum count $m=2$. No extension can reach $m=3$ because the parent itself has count two.

## 5. Algorithm and assumptions

1. Build transaction ID sets.
2. Intersect lists to extend a prefix.
3. Prune small intersections and search depth first.

**When to use it.** Moderate item vocabularies with efficient set or bit operations. Transaction identifiers are stable across lists.

**A point to watch.** A union counts either item rather than simultaneous presence.

## 6. Experimental design

**Preprocessing Required:** Use binary presence per basket and remove repeated copies within that basket.

**Evaluation design:** Mine only the discovery records. Freeze candidate patterns and measure support on a disjoint set. If records come from recurring customers, split by customer or time.

**Sanity Check:** Verify intersection sizes against direct mask products.

**Question for the experiment.** Which frequent extensions would have small difference sets? Check whether their support stays high on the holdout sample.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum count | Pruning | Too many sets | Drops useful sets |
| Depth limit | Pattern length | Truncation | Large search |

**Strengths (Pros):**

- Fast intersections
- Depth-first memory reuse

**Weaknesses (Cons):**

- Long lists consume memory
- Exponential outputs

**Time & Space Complexity:** With $C$ candidate intersections and $w$ bits per machine word, dense bitsets cost $O(C\lceil n/w\rceil)$ operations and $O(d\lceil n/w\rceil)$ initial words plus recursion. A stored itemset count is a lookup.

</details>

## 7. Problems

1. How many IDs remain if a new item occurs only in rows 2 and 3?
2. Derive the count for two extensions of a common parent using only their exceptions.
3. Compute the three-way count by intersections and by subtracting the union of two overlapping difference sets.

<details>
<summary>Solution to problem 1</summary>

None. Its intersection with the prefix mask for rows 1 and 4 is empty.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/39_eclat.ipynb) · [FP-Growth](38_fp_growth.md) · [Association Rule Learning](40_association_rules.md)
