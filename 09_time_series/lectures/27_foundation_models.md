# 09.3k · TimesFM, Moirai and Chronos

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/27_foundation_models.md) · [Lecture](../lectures/27_foundation_models.md) · [Notebook](../notebooks/27_foundation_models.ipynb)

**Syllabus coverage.** Foundation models (TimesFM, Moirai, Chronos)

## 1. How can a model trained on other series forecast a new one?

A time-series foundation model learns across many sequences and can condition on a new history without retraining. Input units and token construction determine which differences the model can perceive.

![TimesFM, Moirai and Chronos · Raw series and Twice the scale](../diagrams/27_foundation_models.svg)

Both histories have the same shape after division by their own mean absolute value. Physical units must be restored separately.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x$ | T context values |
| $s$ | positive scale |
| $P$ | N by L patch matrix |
| $E$ | L by d learned projection |
| $b_j$ | ordered bin edges |
| $q_t$ | discrete token |

$$
s=\max(\epsilon,T^{-1}\sum_t|x_t|),\quad P_{ij}=x_{iL+j}/s,\quad Z=PE\tag{1}
$$

The patch equation uses zero-based indices and complete nonoverlapping patches as an illustration. TimesFM uses a decoder-only patch model. Moirai uses masked modeling, multiple patch sizes and distributional outputs across variable collections. Original Chronos scales and quantizes series into tokens.

$$
q_t=j\ \text{if}\ b_j\le x_t/s<b_{j+1},\qquad L_{\rm token}=-\sum_t\log p_\theta(q_t\mid q_{<t},\text{context})\tag{2}
$$

This categorical target illustrates Chronos-style training. A predicted representative bin value $c_j$ becomes $sc_j$ in original units. Handle endpoints with outer bins. Continuous patch forecasts use different losses. Compare all families on identical origins and horizons.

## 3. A worked example

Multiply **Scaled patches** by **Mean and contrast**. Predict the dimensions of **Patch tokens** and compute its top-left entry.

![Scaled patches times Mean and contrast gives Patch tokens](../diagrams/matrix/27_foundation_models.svg)

$$
\begin{bmatrix}2/3&4/3\\4/3&2/3\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&-1\\1/2&1\end{bmatrix}=\begin{bmatrix}1&2/3\\1&-2/3\end{bmatrix}\tag{3}
$$

The first entry is $(2/3)(1/2) + (4/3)(1/2)=1$. Both rows have mean one but opposite within-patch changes. The contrast coordinate distinguishes rising and falling patches even after scaling.

### What error comes from tokenization alone?

Take a normalized interval of width two and partition it into K equal bins. Decode to each midpoint and multiply back by positive scale s. The largest in-bin displacement is half a bin.

$$
|x-\hat x|\le s\frac{2/K}{2}=s/K\tag{4}
$$

With scale three and 12 bins, rounding costs at most 0.25 inside the interval. Clipping outside the supported range breaks this bound. Predicting the wrong bin adds a separate source of error.

## 4. Why not scale using the complete series?

A future spike can change every earlier token. Fit any context-dependent scale before observing the forecast period.

### How much error can binning introduce?

For a midpoint bin of width 0.2 and context scale ten, the maximum rounding error is one original unit away from clipping. Saturated outer bins need a separate check.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Context length | available historical evidence | lost cycles | slow or truncated inputs |

**Strength.** Pretraining can help sparse series.

**Assumptions and limitations.** Zero-shot accuracy depends on domain overlap and data provenance. Check evaluation contamination and seasonal baselines.

**Time and space.** Projecting N patches costs $O(NLd)$ with $O(Nd)$ outputs. A dense attention head stores $O(N^2)$ scores.

## 6. Experiment

Compare scale normalization and midpoint quantization across bin counts without downloading model weights.

<details>
<summary>Worked solution</summary>

In-range rounding error is at most half a bin in scaled coordinates. Compare that bound in original units.

</details>

## 7. Problem set

1. Why not scale using the complete series?
2. How much error can binning introduce?
3. Compare scale normalization and midpoint quantization across bin counts without downloading model weights.

[Open the problem set](../notebooks/27_foundation_models.ipynb) · [Time Series Transformers](../notes/20_temporal_transformers.md) · [DeepAR](../notes/30_deepar.md)

Further reading · [TimesFM](https://arxiv.org/abs/2310.10688) · [Moirai](https://arxiv.org/abs/2402.02592) · [Chronos](https://arxiv.org/abs/2403.07815)
