# 04.5.d · Association Rule Learning

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/40_association_rules.ipynb)

## 1. How persuasive is a rule with 90 percent confidence?

Nine out of ten shoppers who buy tea also buy bread. If 95 percent of all shoppers buy bread, the rule actually selects people less likely to buy it.

Association rules quantify how the presence of one itemset changes the frequency of another.

```text
A present: 2 baskets -> B present: 2   confidence 1
all rows:  4 baskets -> B present: 3   baseline 0.75
```

## 2. Mathematical formulation

Each of $n$ records has a row in a binary incidence matrix $X$ with $d$ item columns. $X_{ij}=1$ means item $j$ occurs in record $i$.

| Symbol | Meaning and dimensions |
|---|---|
| $A,B$ | Disjoint premise and consequent |
| $a,b$ | Binary occurrence vectors of length $n$ |
| $s_A,s_B$ | Marginal support fractions |
| $c_{AB}$ | Joint occurrence count |

$$
c_{AB}=a^\top b,\qquad s_{AB}=c_{AB}/n\qquad\tag{1}
$$

Read the arrow as a conditional statement. Support is the fraction containing both sides, confidence estimates $P(B\mid A)$ and lift compares that conditional probability with $P(B)$. Confidence needs $s_A>0$. Lift also needs $s_B>0$.

$$
\operatorname{conf}(A\to B)=s_{AB}/s_A,\qquad\operatorname{lift}=s_{AB}/(s_As_B)\qquad\tag{2}
$$

Stack $M=[a,b]$. The diagonal of $M^\top M$ counts each event and the off-diagonal counts their intersection. Divide joint count by the premise count for confidence. Divide again by the background rate of $B$ for lift. Population independence gives population lift one. Sampling variation can move empirical lift away from one. Filter on support and confidence before evaluating on fresh records.

## 3. The baseline hidden in confidence

Let $s_A,s_B$ be positive supports and $s_{AB}$ their joint support. For a uniformly chosen observed basket, $E[\mathbf1_A\mathbf1_B]=s_{AB}$ because the product indicates joint occurrence. Subtracting the product of the marginal means gives

$$
\operatorname{Cov}(\mathbf1_A,\mathbf1_B)=s_{AB}-s_As_B=s_As_B(\operatorname{lift}-1).\qquad\tag{3}
$$

The sign of the association depends on whether lift exceeds one. If 20 of 100 shoppers buy tea, 95 buy bread and 18 buy both, confidence is 0.9 while lift is $18/19$ and covariance is $0.18-0.20(0.95)=-0.01$. A rule with a common consequent can be very confident even under independence.

## 4. A worked example

![Events transpose multiplied by Events gives Joint counts.](../diagrams/40_association_rules.svg)

Find entry $(2,2)$ of **Joint counts**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1&0&0\\1&1&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1\\1&1\\0&1\\0&0\end{bmatrix}=\begin{bmatrix}2&2\\2&3\end{bmatrix}\qquad\tag{4}
$$

Two of four baskets contain A and three contain B. Both A baskets contain B, so confidence is 1 and lift is $1/(3/4)=4/3$. Reversing the rule gives confidence $2/3$ with the same lift.

## 5. Algorithm and assumptions

1. Mine frequent unions.
2. Split each union into premise and conclusion.
3. Rank and validate directional rules.

**When to use it.** Interpretable basket recommendations and exploratory co-occurrence. Marginals are nonzero and stable enough for ratios.

**A point to watch.** A high-confidence rule can have lift one or below.

## 6. Experimental design

**Preprocessing Required:** Use binary presence per basket and remove repeated copies within that basket.

**Evaluation design:** Mine only the discovery records. Freeze candidate patterns and measure support on a disjoint set. If records come from recurring customers, split by customer or time.

**Sanity Check:** Compare held-out confidence against the held-out consequent rate.

**Question for the experiment.** Which rule looks strongest by confidence and which by lift? Recheck each ranking on held-out baskets.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Support | Evidence floor | Rare coincidences | Rare signals lost |
| Confidence | Conditional cutoff | Weak implications | Only common outcomes |

**Strengths (Pros):**

- Readable rules
- Lift adjusts base rates

**Weaknesses (Cons):**

- Multiple testing
- Direction is not causation

**Time & Space Complexity:** An itemset of size $l$ admits $2^l-2$ directed splits. Cached support gives constant arithmetic per split and storage proportional to saved supports and rules. Matching a rule costs $O(l)$.

</details>

## 7. Problems

1. Can reversing a rule change lift?
2. Connect lift to indicator covariance and construct a high-confidence rule with negative covariance.
3. Build a two-by-two contingency table and recover confidence, lift and covariance from its margins.

<details>
<summary>Solution to problem 1</summary>

No. Both the joint frequency and the product of marginal frequencies are symmetric. Confidence can change.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/40_association_rules.ipynb) · [Eclat](39_eclat.md) · [Sequential Pattern Mining](41_sequential_patterns.md)
