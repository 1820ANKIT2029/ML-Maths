# 12.5b · Categorical Encoding

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/09_encoding.md) · [Lecture](../lectures/09_encoding.md) · [Notebook](../notebooks/09_encoding.ipynb)

**Syllabus coverage.** Categorical Encoding (Label, Ordinal, OHE, Dummy, Binary, BaseN, Hashing, Target, LOO, WoE, James-Stein, Frequency, Embeddings)

## 1. How can a category become a useful number without giving away its label?

A product category may be unordered, ordered or extremely rare. One-hot features keep identities separate. A target encoder compresses a category into an estimated response rate, which must be computed without the recipient's own outcome.

![Categorical Encoding · Orange rows receive statistics computed on teal rows. The final test rows use all six training examples.](../diagrams/09_encoding.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $G$ | n by k one-hot matrix |
| $y$ | training labels |
| $c$ | category counts |
| $\mu$ | training response mean |
| $\alpha$ | positive prior weight |
| $m$ | smoothed category rates |

$$
c=G^\top\mathbf1,\quad m=(\operatorname{diag}(c)+\alpha I)^{-1}(G^\top y+\alpha\mu\mathbf1),\quad z_{\rm new}=G_{\rm new}m\tag{1}
$$

Each category sum receives alpha pseudo-observations at the training mean. Estimate even the global mean inside the allowed fold. Assign unseen categories the training mean explicitly. For a row i belonging to category g, the unsmoothed leave-one-out rate is

$$
z_i=\frac{\sum_{j:g_j=g}y_j-y_i}{c_g-1},\qquad c_g>1\tag{2}
$$

Singletons need an independent fallback. Leave-one-out can introduce within-category dependencies. Prefer cross-fitting with groups or time boundaries matching deployment.

## 3. A worked example

Multiply **Membership transpose** by **Targets**. Predict the shape of **Positive counts** and compute its top-left entry.

![Membership transpose times Targets gives Positive counts](../diagrams/matrix/09_encoding.svg)

$$
\begin{bmatrix}1&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\\1\end{bmatrix}=\begin{bmatrix}1\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(0) + (0)(1)=1$. Both categories have one success. Their denominators are two and one, so their raw rates are 0.5 and one. The singleton rate reveals its target.

### How does smoothing affect a singleton?

Take one positive example, prior mean 0.4 and prior weight four.

$$
m=(1+4\cdot0.4)/(1+4)=0.52\tag{4}
$$

Shrinkage softens the label's contribution but cannot eliminate self-leakage. Cross-fitting remains necessary.

## 4. Why is arbitrary integer coding dangerous?

A linear model treats codes as ordered distances, even when the labels are unrelated.

### Why remove one dummy variable?

With an intercept, indicators for all exhaustive categories sum to that intercept. Dropping a reference removes this linear dependence.

### Why the category means decouple

For one-hot rows, $G^\top G=\operatorname{diag}(c)$. With fixed fold mean $\mu$ and $\alpha\ge0$, minimize $\|y-Gm\|^2+\alpha\|m-\mu\mathbf1\|^2$. Setting the gradient to zero gives $(G^\top G+\alpha I)m=G^\top y+\alpha\mu\mathbf1$. The inverse requires $c_g+\alpha>0$ for every column. With a zero count and zero penalty there is no identified category estimate. Use a training-only fallback.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Prior weight | shrinkage | rare levels memorize | groups indistinguishable |

**Strength.** Compact representations support high cardinality.

**Assumptions and limitations.** Category drift changes meanings. Never compute supervised encodings on the entire dataset before validation.

**Time and space.** A keyed lookup costs expected $O(n+k)$ work and $O(k)$ storage.

| Method or check | How to use it |
|---|---|
| **Label** | Use class indices for outcomes. |
| **Ordinal** | Encode a documented order. |
| **One-hot** | Create an indicator for every level. |
| **Dummy** | Drop one reference with an intercept. |
| **Binary** | Encode an index by bits. |
| **BaseN** | Represent the index in a chosen radix. |
| **Hashing** | Map tokens into fixed buckets with collision risk. |
| **Target** | Estimate a smoothed conditional mean. |
| **LOO** | Exclude the current response. |
| **WoE** | Compare smoothed log shares among positive and negative cases. |
| **James–Stein** | Shrink noisy group means toward a shared center. |
| **Frequency** | Encode the training proportion of a level. |
| **Embeddings** | Learn a dense vector per category using training loss. |

## 6. Experiment

Compare memorized and out-of-fold target rates for unique IDs. Hold the fold prior independent of the recipient.

<details>
<summary>Worked solution</summary>

A full-data lookup reproduces the labels. Cross-fitted unseen IDs should receive only a fold mean.

</details>

## 7. Problem set

1. Why is arbitrary integer coding dangerous?
2. Why remove one dummy variable?
3. Compare memorized and out-of-fold target rates for unique IDs. Hold the fold prior independent of the recipient.

[Open the problem set](../notebooks/09_encoding.ipynb) · [Aggregation and Group Features](../notes/20_group_features.md) · [Data Leakage Prevention](../notes/29_leakage.md)

Further reading · [Target](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html) · [Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)
