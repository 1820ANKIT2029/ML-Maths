# 12.8d · Projection and Feature Selection

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/25_reduction_selection.md) · [Lecture](../lectures/25_reduction_selection.md) · [Notebook](../notebooks/25_reduction_selection.ipynb)

**Syllabus coverage.** Dim Reduction as Selection (6)

## 1. When does reducing dimension actually remove a source column?

Selection keeps raw columns. Projection forms combinations that may require every original input. This distinction matters when the goal is reducing collection cost rather than estimator size.

![Projection and Feature Selection · Selecting one field requires only that input. A single principal component can still depend on every field.](../diagrams/25_reduction_selection.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | centered observations |
| $V_k$ | d by k orthonormal loadings |
| $S$ | coordinate selector |
| $h_j$ | feature leverage |

$$
Z_{\rm proj}=XV_k,\qquad Z_{\rm select}=XS,\qquad h_j=\sum_{\ell=1}^k V_{j\ell}^2\tag{1}
$$

Leverage is the squared length of a loading row. It quantifies how strongly that coordinate appears in the retained subspace. Ranking raw features by leverage is a heuristic. Orthonormality gives a useful check.

$$
\sum_j h_j=\operatorname{tr}(V_k^\top V_k)=k\tag{2}
$$

A few high scores may correspond to redundant features. Use held-out risk and actual acquisition cost to compare methods. Supervised projection must use training labels only.

## 3. A worked example

Multiply **Raw rows** by **Unit loading**. Predict the shape of **Projected values** and compute its top-left entry.

![Raw rows times Unit loading gives Projected values](../diagrams/matrix/25_reduction_selection.svg)

$$
\begin{bmatrix}1&2\\3&4\end{bmatrix}\quad\times\quad\begin{bmatrix}3/5\\4/5\end{bmatrix}=\begin{bmatrix}11/5\\5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3/5) + (2)(4/5)=11/5$. Both original fields are needed for scores 2.2 and five. Leverages 0.36 and 0.64 sum to one.

### Why can two loading matrices describe the same selection scores?

Rotate the retained basis by an orthogonal k by k matrix R.

$$
(V_kR)(V_kR)^\top=V_kV_k^\top\tag{4}
$$

The diagonal of this projector is unchanged. Individual loadings can differ even while leverage remains fixed.

## 4. Does sparse PCA necessarily eliminate an input?

Only a feature with zero loading across every retained component can be omitted from the projection, subject to preprocessing.

### What if a discarded feature has tiny variance but determines the label?

An unsupervised reconstruction score can look excellent despite poor task performance.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Component count | latent dimension | target information lost | little compression |

**Strength.** Projection handles correlated blocks.

**Assumptions and limitations.** Maximal feature variance can ignore predictive signals.

**Time and space.** Applying a dense projection costs $O(ndk)$ time with $O(dk)$ weights. Selection copies $O(nk)$ values.

| Method or check | How to use it |
|---|---|
| **PCA leverage** | Rank raw rows by retained subspace energy. |
| **Sparse PCA** | Encourage zero loadings. |
| **Truncated SVD** | Inspect terms in sparse latent directions. |
| **NMF** | Inspect additive parts on nonnegative data. |
| **PLS** | Find components aligned with training responses. |
| **Feature agglomeration** | Cluster similar columns and choose representatives if raw selection is required. |

## 6. Experiment

Compare fold-local PCA with supervised screening at equal output widths.

<details>
<summary>Worked solution</summary>

Check validation errors and count raw columns needed by the chosen pipeline.

</details>

## 7. Problem set

1. Does sparse PCA necessarily eliminate an input?
2. What if a discarded feature has tiny variance but determines the label?
3. Compare fold-local PCA with supervised screening at equal output widths.

[Open the problem set](../notebooks/25_reduction_selection.ipynb) · [Dimension Reduction for Visualization](../notes/15_visual_projection.md) · [Filter Methods](../notes/22_filter_selection.md)

Further reading · [Projection](https://scikit-learn.org/stable/modules/decomposition.html) · [Selection](https://scikit-learn.org/stable/modules/feature_selection.html)
