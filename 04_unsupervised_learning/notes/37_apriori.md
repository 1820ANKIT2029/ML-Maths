# 04.5.a · Apriori Algorithm

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/37_apriori.ipynb)

## 1. Does a popular collection of pairs imply a popular triple?

Every pair of three products appears in at least one order. Before recommending the complete bundle we must determine whether any shopper chose all three.

Apriori finds itemsets that occur often enough in a transaction collection.

```text
frequent A     frequent B
          \   /
       test {A,B} -> count 1 -> prune its supersets
```

## 2. Mathematical formulation

Each of $n$ records has a row in a binary incidence matrix $X$ with $d$ item columns. $X_{ij}=1$ means item $j$ occurs in record $i$.

| Symbol | Meaning and dimensions |
|---|---|
| $A$ | Candidate itemset |
| $s_A$ | Binary occurrence vector of length $n$ |
| $\tau$ | Minimum support fraction |
| $F_k$ | Frequent sets of size $k$ |

$$
s_A=\bigodot_{j\in A}X_{:j}\qquad\tag{1}
$$

A candidate belongs to $F_k$ when it contains exactly $k$ items and has at least $\lceil n\tau\rceil$ supporting records. A row of $s_A$ is one only if that transaction contains every item in the candidate.

$$
F_k=\{A:|A|=k,\ \mathbf1^\top s_A/n\ge\tau\}\qquad\tag{2}
$$

The symbol $\odot$ means entrywise multiplication. For $A\subset B$, each extra indicator can only keep or lower a product, so $s_B\le s_A$ elementwise. If any immediate subset fails support, discard the candidate. Conversely, for a frequent sorted $(k+1)$-set, deleting either of its last two items gives two frequent $k$-sets sharing the first $k-1$ items. Joining such pairs and testing every immediate subset therefore misses no frequent set. The matrix $X^\top X$ gives all pair counts. Larger sets require joint occurrence checks.

## 3. Necessary conditions and a false converse

Consider baskets $AB,AC,BC$. Each pair has support $1/3$, yet $ABC$ has support zero. At threshold $\tau=1/3$ every pair passes. In general let $p_A=\mathbf1^\top s_A/n$ be a support fraction. The events of containing $AB$ and containing $AC$ intersect in the event of containing $ABC$. Their union lies inside the event of containing $A$, so $p_{AB}+p_{AC}-p_{ABC}\le p_A$. Together with nonnegativity and pairwise pruning this gives

$$
\max(0,p_{AB}+p_{AC}-p_A)\le p_{ABC}\le\min(p_{AB},p_{AC},p_{BC}).\qquad\tag{3}
$$

For the example the lower bound is $1/3+1/3-2/3=0$. Subset tests eliminate impossible candidates but a surviving candidate still needs a count.

## 4. A worked example

![Item rows multiplied by Basket rows gives Pair counts.](../diagrams/37_apriori.svg)

Find entry $(1,1)$ of **Pair counts**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1&0\\1&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1\\1&0\\0&1\end{bmatrix}=\begin{bmatrix}2&1\\1&2\end{bmatrix}\qquad\tag{4}
$$

Both singletons appear twice but they overlap once. At minimum support 0.5 each singleton qualifies and the pair fails. No superset of the pair can pass.

## 5. Algorithm and assumptions

1. Count frequent single items.
2. Join frequent sets and test every immediate subset.
3. Count surviving candidates and repeat.

**When to use it.** Sparse baskets with short recurring combinations. Baskets have consistent item definitions.

**A point to watch.** High support alone says nothing about association beyond each item's frequency.

## 6. Experimental design

**Preprocessing Required:** Use binary presence per basket and remove repeated copies within that basket.

**Evaluation design:** Mine only the discovery records. Freeze candidate patterns and measure support on a disjoint set. If records come from recurring customers, split by customer or time.

**Sanity Check:** Compare candidate counts and replicated support at two thresholds.

**Question for the experiment.** Which extra candidates appear at the lower threshold? Check whether their discovery support repeats on the holdout sample.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Support | Frequency cutoff | Candidate explosion | Misses rare patterns |
| Maximum size | Search depth | Misses interactions | Long enumeration |

**Strengths (Pros):**

- Exact support pruning
- Simple counts

**Weaknesses (Cons):**

- Many database scans
- Exponential worst case

**Time & Space Complexity:** For $C$ tested candidates of length up to $l$, naive checks cost $O(nCl)$ time and $O(Cl)$ candidate storage. A new basket check costs $O(l)$ per set with hashing.

</details>

## 7. Problems

1. Can an infrequent pair belong to a frequent triple?
2. Prove the lower bound for triple support and give a candidate passing all pair tests with count zero.
3. Generate all pair counts and the triple count on three baskets using binary column products.

<details>
<summary>Solution to problem 1</summary>

No. Every supporting basket for the triple also supports that pair.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/37_apriori.ipynb) · [FP-Growth](38_fp_growth.md) · [Eclat](39_eclat.md)
