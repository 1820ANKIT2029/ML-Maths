# 04.5.e · Sequential Pattern Mining

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/41_sequential_patterns.ipynb)

## 1. Should one enthusiastic visitor count three times?

A visitor opens three product pages and checks out once. Each product view can precede the checkout, but the visitor supplies only one history containing the pattern.

Sequential mining finds ordered patterns across event histories.

```text
history 1   A -> B -> B    A then B: yes (count once)
history 2   B -> B -> A    A then B: no
```

## 2. Mathematical formulation

Each of $n$ sequences contains ordered events from $d$ possible symbols. Row $t$ of $X$ is the one-hot event at time $t$ in one sequence.

| Symbol | Meaning and dimensions |
|---|---|
| $A$ | Ordered pattern |
| $T$ | Length of one history |
| $U$ | Strict upper triangular order mask $T\times T$ |
| $s(A)$ | Fraction of histories containing $A$ as a subsequence |

$$
U_{ij}=\mathbf1[i<j],\qquad C=X^\top U X\qquad\tag{1}
$$

In $X^\top UX$ the index on the left refers to the earlier event and the index on the right to the later event. Using $i<j$ excludes self-pairs. Gaps cost nothing for this subsequence definition.

$$
s(A)=\frac1n\sum_h\mathbf1[A\text{ occurs in history }h]\qquad\tag{2}
$$

Entry $C_{ab}$ counts ordered pairs of positions carrying $a$ then $b$. Convert positive counts to one before summing sequence support. With unrestricted gaps, an earliest prefix match leaves the longest possible suffix. Project each matching history to that suffix and count distinct histories supporting each next event. Extensions cannot gain support.

## 3. Counting embeddings with a recurrence

Let $F(i,j)$ count ways to match the first $j$ pattern symbols within the first $i$ events. A match either skips event $i$ or uses it for the last required symbol. With event $x_i$ and pattern symbol $p_j$,

$$
F(i,j)=F(i-1,j)+\mathbf1[x_i=p_j]F(i-1,j-1).\qquad\tag{3}
$$

Set $F(i,0)=1$ and $F(0,j)=0$ for $j>0$. In a single array, decreasing $j$ keeps the entry for $j-1$ at its previous-row value until it is used. For pattern AA and a single event A, increasing $j$ would change $(1,0,0)$ first to $(1,1,0)$ and then to $(1,1,1)$, counting the same event twice. For history support, convert each final count to a positive-count indicator before averaging.

## 4. A worked example

![Order mask multiplied by Events A B B gives Future counts.](../diagrams/41_sequential_patterns.svg)

Find entry $(1,2)$ of **Future counts**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}0&1&1\\0&0&1\\0&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\0&1\end{bmatrix}=\begin{bmatrix}0&2\\0&1\\0&0\end{bmatrix}\qquad\tag{4}
$$

The first row shows two later B events. The history ABB contains two matching position pairs for A then B but contributes only one to the support count. In BBA there is no such match.

## 5. Algorithm and assumptions

1. Order events within each record.
2. Match a prefix and retain its suffix.
3. Extend frequent prefixes by later events.

**When to use it.** Click paths and event sequences with a known order. Timestamps are ordered consistently and gaps are unrestricted here.

**A point to watch.** Sorting each sequence by event name destroys its order.

## 6. Experimental design

**Preprocessing Required:** Preserve event order and sequence boundaries.

**Evaluation design:** Mine only the discovery records. Freeze candidate patterns and measure support on a disjoint set. If records come from recurring customers, split by customer or time.

**Sanity Check:** Compare support of a pattern and its reverse on new histories.

**Question for the experiment.** How different are the support estimates for a path and its reversal? Does the difference persist on held-out histories?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum support | Pruning | Search explosion | Misses rare paths |
| Maximum length | Pattern horizon | Truncates journeys | Long recursion |

**Strengths (Pros):**

- Preserves order
- Allows gaps

**Weaknesses (Cons):**

- Large search spaces
- Timestamp ambiguity

**Time & Space Complexity:** With one scan per projected history and suffix pointers, work is $O(P)$ plus output for total scanned length $P$. The notebook searches and copies a suffix for each distinct symbol. A length-$T$ row with $q$ distinct symbols can therefore take $O(Tq)$ time and copied space in a single projection step. Matching one pattern takes $O(T)$.

</details>

## 7. Problems

1. Why does using the earliest possible prefix match preserve later extensions?
2. Prove the recurrence and explain why forward updates fail on repeated symbols.
3. Count matches of AA in AAA and A. Convert the results to support across both histories.

<details>
<summary>Solution to problem 1</summary>

Its suffix contains every position left by a later match. This argument needs the unrestricted-gap convention.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/41_sequential_patterns.ipynb) · [Association Rule Learning](40_association_rules.md) · [Eclat](39_eclat.md)
