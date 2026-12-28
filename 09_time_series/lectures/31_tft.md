# 09.4d · Temporal Fusion Transformer

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/31_tft.md) · [Lecture](../lectures/31_tft.md) · [Notebook](../notebooks/31_tft.ipynb)

**Syllabus coverage.** TFT

## 1. Which inputs are known in advance and which only become available later?

TFT separates static attributes, historical measurements and known future covariates. It combines variable selection, recurrent local processing, gated residual blocks and attention to predict several quantiles at once.

![Temporal Fusion Transformer · Calendar and History](../diagrams/31_tft.svg)

These illustrative selection weights shift toward the calendar near an event. The weights sum to one for each date.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $V_t$ | m transformed features by d channels |
| $a_t$ | m selection logits |
| $w_t$ | selection probabilities |
| $z_t$ | selected representation |
| $H$ | horizons |
| $Q$ | quantile levels |

$$
w_t=\operatorname{softmax}(a_t),\qquad z_t=V_t^\top w_t\tag{1}
$$

Static context can condition the weights. Local recurrent processing summarizes short patterns. Temporal attention retrieves relevant encoded dates under an availability mask. Each horizon h and level q has a predicted quantile $\hat y_{h,q}$. With residual $r_{hq}=y_{T+h}-\hat y_{h,q}$ minimize

$$
L=\frac1{H|Q|}\sum_{h=1}^H\sum_{q\in Q}\max(qr_{hq},(q-1)r_{hq})\tag{2}
$$

Each output gets its own asymmetric penalty. Prediction intervals need later coverage checks. Variable selection and attention weights summarize internal computations, not intervention effects.

## 3. A worked example

Multiply **Feature transpose** by **Selection weights**. Predict the dimensions of **Selected vector** and compute its top-left entry.

![Feature transpose times Selection weights gives Selected vector](../diagrams/matrix/31_tft.svg)

$$
\begin{bmatrix}2&0&1\\0&4&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/4\\1/4\end{bmatrix}=\begin{bmatrix}5/4\\5/4\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1/2) + (0)(1/4) + (1)(1/4)=5/4$. The result is $(1.25,1.25)^\top$. Equal output coordinates can arise from unequal feature weights and different feature magnitudes.

### How can a feature receive a large selection weight but have little effect?

Let $v_j$ be the representation of variable j and let z be the softmax-weighted average. Hold the representations fixed. Differentiating the normalized exponentials gives $\partial w_i/\partial a_j=w_i(\mathbf1[i=j]-w_j)$. Multiply by $v_i$ and sum over $i$ to obtain the selection derivative.

$$
\frac{\partial z}{\partial a_j}=w_j(v_j-z)\tag{4}
$$

At weight 0.8 a variable equal to the current pooled vector gives a zero derivative. Even a large selection weight alone says little about the downstream forecast's sensitivity.

## 4. Can weights change without changing the mixture?

If two feature rows coincide, exchanging their weight leaves the output fixed. A weight alone is not unique evidence of feature importance.

### What if a feature is unavailable at prediction time?

Block it before normalization. If all variables are blocked, use a defined fallback because the softmax denominator would vanish. With worked weights $(0.5,0.25,0.25)$ removing feature one renormalizes the rest to $(0.5,0.5)$, giving $(0.5,2.5)$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Attention window | historical reach | lost recurring events | expensive attention |

**Strength.** Supports mixed availability and multiple horizons.

**Assumptions and limitations.** Inspect forecast vintages of future variables. A realized future price is not always known today.

**Time and space.** N encoded dates and H decoder queries require $O(HNd)$ mixing and $O(HN)$ scores per width-d head.

## 6. Experiment

Increase the score of one variable and compare two selected channels. Check the effect of blocking that variable.

<details>
<summary>Worked solution</summary>

The mixed representation remains in the convex hull of available feature rows.

</details>

## 7. Problem set

1. Can weights change without changing the mixture?
2. What if a feature is unavailable at prediction time?
3. Increase the score of one variable and compare two selected channels. Check the effect of blocking that variable.

[Open the problem set](../notebooks/31_tft.ipynb) · [Time Series Transformers](../notes/20_temporal_transformers.md) · [Quantile Regression](../notes/28_quantile_regression.md)

Further reading · [Temporal Fusion Transformers](https://arxiv.org/abs/1912.09363)
