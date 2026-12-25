# 12.7e · Automated Feature Engineering

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/21_automated_features.md) · [Lecture](../lectures/21_automated_features.md) · [Notebook](../notebooks/21_automated_features.ipynb)

**Syllabus coverage.** Automated FE (Featuretools/DFS, AutoFeat, TPOT, H2O, OpenFE, Feature Engine)

## 1. How can a search over derived features avoid discovering accidental shortcuts?

Feature generators compose operations such as sums, products and group means. More combinations provide opportunities for both useful structure and chance correlations. Treat generation and selection as part of the fitted pipeline.

![Automated Feature Engineering · Only the selected recipe travels to validation. Every aggregate must respect the same observation cutoff as the original features.](../diagrams/21_automated_features.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | input table |
| $\mathcal G$ | allowed operations |
| $Z$ | n by p generated features |
| $S$ | p by k column selector |
| $f$ | fitted model |

$$
Z=[g_1(X),\ldots,g_p(X)],\quad X'=ZS,\quad g_j\in\mathcal G\tag{1}
$$

A selector contains one coordinate vector per chosen column. Scores for supervised screening must be recomputed for each training fold. To discourage expensive formulas minimize a validation objective with an explicit cost budget or penalty.

$$
J(S)=\hat R_{\rm val}(f_S)+\lambda\sum_{j\in S}c_j\tag{2}
$$

Here S also denotes selected indices and $c_j$ is computation cost. Positive lambda converts cost to loss units. Audit generated formulas and reserve an independent test after searching.

## 3. A worked example

Multiply **Candidate rows** by **Selector**. Predict the shape of **Chosen columns** and compute its top-left entry.

![Candidate rows times Selector gives Chosen columns](../diagrams/matrix/21_automated_features.svg)

$$
\begin{bmatrix}2&3&6\\4&1&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&0\\0&1\end{bmatrix}=\begin{bmatrix}2&6\\4&4\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1) + (3)(0) + (6)(0)=2$. The original first field and its product with the second survive. The second input is still required to compute the product in production.

### How fast does pair generation grow?

For d distinct inputs, one commutative product per unordered pair gives

$$
p=d(d-1)/2\tag{4}
$$

At 100 inputs this already creates 4950 products before any recursive composition.

## 4. Can an unsupervised aggregate leak?

Yes. A group total can include future transactions even when no labels are used.

### Why retain feature lineage?

A selected formula can silently depend on a deleted source field or an unavailable timestamp.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Expression depth | composition complexity | misses interactions | explosive search |

**Strength.** Systematic search can expose useful interactions.

**Assumptions and limitations.** Automatic rules cannot infer which columns exist at serving time.

**Time and space.** Evaluating p constant-cost row formulas costs $O(np)$ work and materialized space before fitting.

| Method or check | How to use it |
|---|---|
| **Featuretools DFS** | Compose relational aggregation and transformation primitives. |
| **AutoFeat** | Generate nonlinear algebraic candidates. |
| **TPOT** | Search preprocessing and estimator pipelines. |
| **H2O** | Use automated model preprocessing as a baseline and audit generated representations. |
| **OpenFE** | Generate and screen tabular expressions. |
| **Feature-engine** | Compose explicit reusable transformations. |

## 6. Experiment

Compare a linear baseline with automated pair generation and fold-local screening on a planted interaction.

<details>
<summary>Worked solution</summary>

Check validation loss before choosing the recipe. Print selected terms only after refitting on training rows.

</details>

## 7. Problem set

1. Can an unsupervised aggregate leak?
2. Why retain feature lineage?
3. Compare a linear baseline with automated pair generation and fold-local screening on a planted interaction.

[Open the problem set](../notebooks/21_automated_features.ipynb) · [Aggregation and Group Features](../notes/20_group_features.md) · [Wrapper Methods](../notes/23_wrapper_selection.md) · [Automated Pipeline Selection](../notes/41_automl.md)

Further reading · [DFS](https://docs.featuretools.com/en/stable/getting_started/afe.html) · [Synthesis](https://arxiv.org/abs/2211.12507)
