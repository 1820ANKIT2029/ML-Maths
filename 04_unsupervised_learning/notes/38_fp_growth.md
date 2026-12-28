# 04.5.b · FP-Growth

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/38_fp_growth.ipynb)

## 1. Can we change the size of a prefix tree without changing a count?

A store records many baskets containing the same staples. The order in which items enter the tree controls how often their prefixes are shared.

FP-Growth mines frequent sets from shared prefixes of sorted baskets.

```text
root ---- A:3 ---- B:2 ---- suffix:2
   |        +-------------- suffix:1
   +----- B:3 ------------- suffix:3
```

## 2. Mathematical formulation

Each of $n$ records has a row in a binary incidence matrix $X$ with $d$ item columns. $X_{ij}=1$ means item $j$ occurs in record $i$.

| Symbol | Meaning and dimensions |
|---|---|
| $s$ | Minimum count |
| $P$ | Binary prefix rows associated with one suffix |
| $w$ | Occurrence counts of those paths |
| $c$ | Weighted extension counts |

$$
c=P^\top w\qquad\tag{1}
$$

Fix one item order within the current tree. Rows of $P$ represent the paths before nodes labeled $b$ in its conditional pattern base. The formula below requires every item in $A$ to precede $b$ in this order. The index $t$ selects one such row. A prefix with weight 20 has the same effect as 20 separate occurrences of that path.

$$
\operatorname{count}(A\cup\{b\})=\sum_t w_t\prod_{j\in A}P_{tj}\qquad\tag{2}
$$

For suffix $b$, collect paths ending just before each occurrence node. Its node count $w_t$ represents every basket sharing that path and suffix. Every supporting basket visits exactly one $b$ node and contains the whole extension on its prefix, so the sum counts that basket once. Every nonempty set has a unique last item in the current order, which determines its suffix branch. Discard extensions below $s$ and rebuild a conditional tree on the eligible prefixes. Stop when no extension survives.

## 3. Counting nonroot nodes

For each ordered transaction $t$ let $\mathcal P(t)$ be the set of its nonempty prefixes. Each distinct prefix creates exactly one node when first inserted. Thus the node count excluding the root is

$$
N=\left|\bigcup_t\mathcal P(t)\right|\le\sum_t |t|.\qquad\tag{3}
$$

For baskets $AB,AC,AD$, putting A first uses four nodes. Putting it last uses six. The support of A is three either way because node counts for A sum over the same transactions. Frequent-first ordering is a useful compression heuristic.

## 4. A worked example

![Prefix transpose multiplied by Path weights gives Extensions.](../diagrams/38_fp_growth.svg)

Find entry $(2,1)$ of **Extensions**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1&0\\1&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\\3\end{bmatrix}=\begin{bmatrix}3\\5\end{bmatrix}\qquad\tag{4}
$$

Prefixes AB, A and B precede the same suffix with weights 2, 1 and 3. A extends the suffix three times, B five times and AB twice. At count 3 only the first two individual extensions survive.

## 5. Algorithm and assumptions

1. Remove infrequent items and sort by a common order.
2. Insert baskets into a counted prefix tree.
3. Mine conditional prefix trees recursively.

**When to use it.** Dense baskets with repeated prefixes. Prefix sharing is sufficient for compression.

**A point to watch.** Counting each path once ignores its node multiplicity.

## 6. Experimental design

**Preprocessing Required:** Use binary presence per basket and remove repeated copies within that basket.

**Evaluation design:** Mine only the discovery records. Freeze candidate patterns and measure support on a disjoint set. If records come from recurring customers, split by customer or time.

**Sanity Check:** Compare discovered supports with direct basket counts.

**Question for the experiment.** When the minimum count rises, which branches could be pruned before tree construction? Compare the retained patterns on held-out baskets.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Support | Tree pruning | Large conditional trees | Few suffixes |
| Maximum length | Recursion depth | Short patterns only | High output volume |

**Strengths (Pros):**

- Prefix compression
- Avoids candidate joins

**Weaknesses (Cons):**

- Tree overhead
- Can still enumerate exponentially many sets

**Time & Space Complexity:** For $N$ total retained occurrences and maximum length $l$, sorting and insertion cost $O(N\log(l+1))$ with $O(N)$ tree space. This bound uses parent pointers or equivalent links. The notebook copies prefix tuples, which can add $O(Nl)$ time and storage in one tree. Recursion adds conditional tree sizes and output. Basket membership costs $O(l)$ per pattern.

</details>

## 7. Problems

1. Why does the AB extension count equal two when B alone extends five times?
2. Prove the distinct-prefix formula and exhibit two orders giving different tree sizes.
3. Count prefixes of three baskets under two orders and verify that the item counts agree.

<details>
<summary>Solution to problem 1</summary>

Only the joint prefix AB contains both items. Its node weight is two.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/38_fp_growth.ipynb) · [Apriori Algorithm](37_apriori.md) · [Eclat](39_eclat.md)
