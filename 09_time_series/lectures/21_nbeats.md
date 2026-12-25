# 09.3e · N-BEATS

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/21_nbeats.md) · [Lecture](../lectures/21_nbeats.md) · [Notebook](../notebooks/21_nbeats.ipynb)

**Syllabus coverage.** N-BEATS

## 1. How can successive blocks explain different parts of the same history?

N-BEATS predicts both a backcast of the input and a contribution to the future. Each block passes unexplained history forward. Forecasts add across blocks.

![N-BEATS · History and Trend backcast](../diagrams/21_nbeats.svg)

Subtracting the trend leaves the oscillating residual 0, 1, 0, 1, 0, 1 for another block.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $r_l$ | input residual at block l |
| $B_l,F_l$ | history and horizon basis matrices |
| $a_l,b_l$ | predicted coefficient vectors |
| $x,y$ | history and future columns |

$$
r_1=x,\qquad r_{l+1}=r_l-B_l a_l,\quad \hat y=\sum_{l=1}^L F_l b_l\tag{1}
$$

A multilayer network reads $r_l$ and emits both coefficient sets. Substitute the residual recurrence repeatedly. The telescoping differences isolate the portion of history assigned to each block.

$$
x=r_{L+1}+\sum_{l=1}^L B_l a_l,\qquad L_{\rm forecast}=\|y-\hat y\|_2^2/H\tag{2}
$$

Here H is the forecast length. This illustrative objective trains on forecast accuracy. Trend stacks can use polynomial bases and seasonality stacks use Fourier bases. Generic variants learn their bases. The backcast identity alone does not establish a unique decomposition.

## 3. A worked example

Multiply **Trend basis** by **Intercept and slope**. Predict the dimensions of **Backcast** and compute its top-left entry.

![Trend basis times Intercept and slope gives Backcast](../diagrams/matrix/21_nbeats.svg)

$$
\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}2\\3\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(1)=2$. The fit is $(2,3,4)^\top$. Subtract it from $(2,4,4)^\top$ to expose a one-unit deviation in the middle.

### Can an accurate backcast guarantee a good prediction?

Consider a block that reconstructs the entire input, so its residual is zero, but emits zero forecast coefficients. Let the future target be two and four.

$$
r_2=x-B_1a_1=0,\qquad \hat y=F_1b_1=0,\qquad L_{\rm forecast}=(2^2+4^2)/2=10\tag{4}
$$

Exact historical reconstruction still permits large future error. Forecast supervision shapes the shared block parameters and determines which historical structure is useful.

## 4. Can a block improve prediction without perfectly reconstructing history?

Yes. Unpredictable noise can remain in the residual. A forecast objective only rewards what helps on future targets.

### What if two bases share a constant column?

Add a constant coefficient to one forecast block and subtract it from the other. The total is unchanged, so the individual constants cannot be identified from forecast loss alone.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Block count | successive corrections | underfit structure | redundant fits |

**Strength.** Each forecast contribution is directly inspectable.

**Assumptions and limitations.** Multiple blocks may encode the same pattern. Interpret named components cautiously.

**Time and space.** For input length T and H outputs, multiplying two width-k bases costs $O((T+H)k)$ per block plus the coefficient network.

## 6. Experiment

Construct trend and seasonal contributions by hand and verify residual bookkeeping. The coefficients are fixed to isolate the architecture.

<details>
<summary>Worked solution</summary>

The final residual vanishes because the example lies in the span of the two chosen components.

</details>

## 7. Problem set

1. Can a block improve prediction without perfectly reconstructing history?
2. What if two bases share a constant column?
3. Construct trend and seasonal contributions by hand and verify residual bookkeeping. The coefficients are fixed to isolate the architecture.

[Open the problem set](../notebooks/21_nbeats.ipynb) · [N-HiTS](../notes/22_nhits.md) · [DLinear and NLinear](../notes/25_linear_decomposition.md)

Further reading · [N-BEATS](https://arxiv.org/abs/1905.10437)
