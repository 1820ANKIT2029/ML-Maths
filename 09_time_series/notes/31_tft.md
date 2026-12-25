# 09.4d · Temporal Fusion Transformer

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/31_tft.md) · [Lecture](../lectures/31_tft.md) · [Notebook](../notebooks/31_tft.ipynb)

### 1. The Big Picture (What & Why)

**Which inputs are known in advance and which only become available later?**

TFT separates static attributes, historical measurements and known future covariates. It combines variable selection, recurrent local processing, gated residual blocks and attention to predict several quantiles at once.

### 2. How It Works (Intuition & Algorithm)

~~~text
Partition inputs by availability
     |
     v
Select and mix features at each date
     |
     v
Decode horizon-specific quantiles
~~~

### 3. Visual / Diagram

![Temporal Fusion Transformer · Calendar and History](../diagrams/31_tft.svg)

These illustrative selection weights shift toward the calendar near an event. The weights sum to one for each date.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Feature transpose** by **Selection weights**. Predict the dimensions of **Selected vector** and compute its top-left entry.

![Feature transpose times Selection weights gives Selected vector](../diagrams/matrix/31_tft.svg)

$$
\begin{bmatrix}2&0&1\\0&4&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/4\\1/4\end{bmatrix}=\begin{bmatrix}5/4\\5/4\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1/2) + (0)(1/4) + (1)(1/4)=5/4$. The result is $(1.25,1.25)^\top$. Equal output coordinates can arise from unequal feature weights and different feature magnitudes.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Attention window | historical reach | lost recurring events | expensive attention |

**Strength.** Supports mixed availability and multiple horizons.

**Assumptions and limitations.** Inspect forecast vintages of future variables. A realized future price is not always known today.

**Time and space.** N encoded dates and H decoder queries require $O(HNd)$ mixing and $O(HN)$ scores per width-d head.

### 6. Practical Checks & Companion Notebook

**Experiment.** Increase the score of one variable and compare two selected channels. Check the effect of blocking that variable.

**Sanity check.** The mixed representation remains in the convex hull of available feature rows.

[Open the problem set](../notebooks/31_tft.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can weights change without changing the mixture?**

<details>
<summary>Worked solution</summary>

If two feature rows coincide, exchanging their weight leaves the output fixed. A weight alone is not unique evidence of feature importance.

</details>

**Related topics.** [Time Series Transformers](../notes/20_temporal_transformers.md) · [Quantile Regression](../notes/28_quantile_regression.md)

Further reading · [Temporal Fusion Transformers](https://arxiv.org/abs/1912.09363)
