# 12.4b · Duplicates and Inconsistencies

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/05_duplicates.md) · [Lecture](../lectures/05_duplicates.md) · [Notebook](../notebooks/05_duplicates.ipynb)

### 1. The Big Picture (What & Why)

**When do two different strings describe the same entity?**

A customer can appear under several spellings. Matching records before splitting prevents one identity from appearing on both sides. Preserve raw values and use evidence stronger than a name for uncertain matches.

### 2. How It Works (Intuition & Algorithm)

~~~text
Canonicalize without destroying raw data
      |
      v
Block candidates and compare identifying fields
      |
      v
Review uncertain matches and assign stable group IDs
~~~

| Method or check | How to use it |
|---|---|
| **Exact** | Match stable keys or entire normalized rows. |
| **Fuzzy** | Levenshtein counts edits and Jaccard measures token overlap. |
| **Blocking** | Generate candidates by reliable shared fields. |
| **Entity resolution** | Combine several identifiers and review conflicts. |
| **Spell check** | Use a domain-specific vocabulary. |
| **Category standardization** | Map synonyms to controlled codes. |
| **Case** | Use Unicode-aware case folding. |
| **Whitespace** | Trim and collapse repeated spaces. |
| **Casting** | Parse types and quarantine invalid values. |
| **Schema** | Enforce key uniqueness and functional dependencies. |

### 3. Visual / Diagram

![Duplicates and Inconsistencies · Only reviewed matches should determine identity groups. A common name alone can merge unrelated customers.](../diagrams/05_duplicates.svg)

Only reviewed matches should determine identity groups. A common name alone can merge unrelated customers.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $B$ | binary record by token matrix |
| $H$ | pairwise intersections |
| $s_i$ | token count |
| $J_{ij}$ | Jaccard similarity |
| $d$ | edit distance |
| $L$ | longer string length |

$$
H=BB^\top,\quad J_{ij}=\frac{H_{ij}}{s_i+s_j-H_{ij}},\quad s_i=H_{ii}\tag{1}
$$

The dot product counts shared tokens. Inclusion-exclusion counts the union. Route two empty identifiers to review rather than declaring a match. A complementary character score is $1-d/L$ for positive L. Choose a merge threshold using reviewed pairs and a cost model.

$$
R(t)=c_{\rm merge}FP(t)+c_{\rm split}FN(t)\tag{2}
$$

FP counts incorrect merges and FN missed matches at threshold t, weighted by their respective costs. Tune on separate reviewed examples. Linkage rules that use outcomes can leak the target into fold construction.

#### Worked example

Multiply **Token indicators** by **Transpose**. Predict the shape of **Intersections** and compute its top-left entry.

![Token indicators times Transpose gives Intersections](../diagrams/matrix/05_duplicates.svg)

$$
\begin{bmatrix}1&1&0\\1&0&1\\1&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1&1\\1&0&1\\0&1&0\end{bmatrix}=\begin{bmatrix}2&1&2\\1&2&1\\2&1&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(1) + (0)(0)=2$. Rows one and three match exactly. Rows one and two share one of three distinct tokens, giving similarity one third.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Match threshold | required evidence | false merges | fragmentation |

**Strength.** Protects independent evaluation.

**Assumptions and limitations.** Transitive chains can connect records with little direct agreement.

**Time and space.** All pairs cost $O(n^2d)$ for d tokens. Blocking reduces comparisons to the sum of within-block pairs.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compute token overlap before and after normalizing case and spaces. Inspect ambiguous partial matches.

**Sanity check.** The normalized duplicate pair should score one, while a shared first name alone gives a lower score.

[Open the problem set](../notebooks/05_duplicates.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why keep raw fields?**

<details>
<summary>Worked solution</summary>

Canonicalization can be many-to-one. Preserve evidence for reversing incorrect merges.

</details>

**Related topics.** [Data Collection and Ingestion](../notes/02_ingestion.md) · [Group-Aware Splits](../notes/28_group_splits.md)

Further reading · [Pandas](https://pandas.pydata.org/docs/user_guide/merging.html) · [Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
