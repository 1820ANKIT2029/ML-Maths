# 07.5o · Cross-Lingual and Multilingual NLP

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/59_multilingual.md) · [Lecture](../lectures/59_multilingual.md) · [Notebook](../notebooks/59_multilingual.ipynb)

**Syllabus coverage.** Cross-lingual & Multilingual (mBERT, XLM-R, NLLB)

## 1. How can supervision in one language help another language?

Multilingual models share parameters across languages. A toy alignment model makes the transfer assumption visible by fitting a rotation or reflection between paired embedding spaces.

![paired meanings → cross-covariance → orthogonal alignment → target retrieval](../diagrams/59_multilingual.svg)

Build a training dictionary of paired meanings and reserve unseen pairs for evaluation. Estimate the transformation on training rows, transfer held-out examples and compare errors separately for each language direction.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X,Y$ | n paired rows of width d |
| $R$ | d by d orthogonal map |
| $U,\Sigma,V$ | singular value decomposition factors |
| $R^*$ | orthogonal alignment minimizing squared distances |
| $n,d$ | paired word count and vector width |

$$
\min_{R^\top R=I}\|XR-Y\|_F^2=\|X\|_F^2+\|Y\|_F^2-2\max_{R^\top R=I}\operatorname{tr}(R^\top X^\top Y)\tag{1}
$$

Orthogonality preserves the first norm. Factor the cross-product and cycle the trace. The diagonal entries of $V^\top R^\top U$ cannot exceed one, so the objective reaches its bound when this matrix is the identity.

$$
X^\top Y=U\Sigma V^\top,\qquad R^*=UV^\top\tag{2}
$$

This is a diagnostic model. mBERT and XLM-R learn shared contextual representations by multilingual masked pretraining. NLLB trains multilingual translation models. Compare accuracy separately by language and script, including low-resource groups.

## 3. A worked example

Use **Source vectors** as the left matrix and **Axis swap** as the right. Predict the shape of **Target vectors** and compute the top-left entry.

![Source vectors times Axis swap gives Target vectors](../diagrams/matrix/59_multilingual.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0&1\\1&0\end{bmatrix}=\begin{bmatrix}0&1\\1&0\\1&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0) + (0)(1)=0$. The map exchanges coordinates. Every pairwise distance is unchanged, so transfer can succeed even when individual coordinates disagree.

## 4. What if the paired examples span only one direction?

Any orthogonal extension agreeing on the observed direction fits equally well. Unobserved directions are not identified.

### How can a global metric hide a language gap?

If 900 examples in one language score 90 percent and 100 in another score 50 percent, pooled accuracy is $(810+50)/1000=0.86$. Equal language weighting gives $(0.9+0.5)/2=0.70$. Report both group scores alongside any average.

### What is determined by the paired data?

Take both embedding widths equal to $d$ and use a full square SVD of $X^\top Y$. For $B=V^\top R^\top U$, orthogonality gives $B_{jj}\le1$, hence
$$
\operatorname{tr}(R^\top X^\top Y)=\sum_{j=1}^d \sigma_j B_{jj}\le\sum_j \sigma_j.
$$
Equality forces $B_{jj}=1$ for every positive singular value. Each such row and column has squared norm one, so its other entries vanish. On zero singular directions any orthogonal block remains possible. The optimizer is unique at full rank. The example axis swap has determinant $-1$ and is admissible here because reflections are allowed.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Language sampling weight | training exposure | poor minority coverage | other languages displaced |

**Strength.** Shared representations can transfer supervision.

**Assumptions and limitations.** A single orthogonal map assumes compatible geometry. Test unpaired held-out meanings.

**Time and space.** Forming the cross-product costs $O(nd^2)$ and decomposing it $O(d^3)$ with $O(d^2)$ matrix storage.

## 6. Experiment

Recover a shared map using paired training rows and test it on independent vectors as alignment noise grows.

<details>
<summary>Interpret the diagnostic</summary>

At zero noise the held-out error should vanish. Check orthogonality even when the fit deteriorates.

</details>

## 7. Problem set

1. What if the paired examples span only one direction?
2. Use **Source vectors** as the left matrix and **Axis swap** as the right. Predict the shape of **Target vectors** and compute the top-left entry.
3. Recover a shared map using paired training rows and test it on independent vectors as alignment noise grows.

[Open the problem set](../notebooks/59_multilingual.ipynb) · [BERT-Based Contextual Embeddings](../notes/18_contextual_embeddings.md) · [Neural Machine Translation](../notes/45_translation.md)

Further reading · [BERT](https://arxiv.org/abs/1810.04805) · [XLM-R](https://arxiv.org/abs/1911.02116) · [No Language Left Behind](https://arxiv.org/abs/2207.04672)
