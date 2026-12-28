# 09.3i · DLinear and NLinear

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/25_linear_decomposition.md) · [Lecture](../lectures/25_linear_decomposition.md) · [Notebook](../notebooks/25_linear_decomposition.ipynb)

**Syllabus coverage.** DLinear / NLinear

## 1. What can a direct linear map do before we add attention?

DLinear separates a history into a moving trend and a remainder and gives each its own forecast map. NLinear subtracts the last value, forecasts offsets and adds the level back.

![DLinear and NLinear · History and Reference level](../diagrams/25_linear_decomposition.svg)

NLinear uses the last visible level as the reference. It does not use the future mean.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x$ | L historical observations |
| $M$ | L by L moving-average map |
| $W_t,W_r,W$ | H by L forecast maps |
| $e_L$ | last coordinate vector |
| $b$ | H biases |

$$
\hat y_D=W_tMx+W_r(I-M)x+b=[W_r+(W_t-W_r)M]x+b\tag{1}
$$

Distribute both products. For a fixed linear smoother the combined model is affine in the input, though its parameterization changes the learning bias. Define $a=e_L^\top x$. NLinear predicts in coordinates relative to $a$.

$$
\hat y_N=W(x-a\mathbf1_L)+b+a\mathbf1_H\tag{2}
$$

Adding a constant to every input raises $a$ by the same amount. The centered part stays fixed, so every forecast shifts by that constant. Minimize mean squared error over training windows. Keep moving averages inside each observed window.

## 3. A worked example

Multiply **Centering map** by **Lookback**. Predict the dimensions of **Offsets** and compute its top-left entry.

![Centering map times Lookback gives Offsets](../diagrams/matrix/25_linear_decomposition.svg)

$$
\begin{bmatrix}1&0&-1\\0&1&-1\\0&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\6\\4\end{bmatrix}=\begin{bmatrix}-1\\2\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3) + (0)(6) + (-1)(4)=-1$. The last observation is four. Subtracting it gives minus one, two and zero. A forecast of zero offset repeats four.

### What makes a linear forecast respect a level shift?

Suppose the whole input moves by c. For an ordinary affine map subtract the original forecast from the shifted one. For NLinear subtracting the final level inside the model removes the shift before projection.

$$
\Delta\hat y_{\rm affine}=cW\mathbf1_L,\quad \Delta\hat y_N=c\mathbf1_H\tag{4}
$$

Each ordinary output row must sum to one to reproduce every shift. NLinear enforces this behavior through its preprocessing and inverse operation for any learned W.

## 4. When do the DLinear branches cancel the decomposition?

If the two maps coincide, their combined action is simply $Wx+b$ for every choice of the smoother.

### When does an ordinary linear map share NLinear's shift behavior?

The shift changes the output by $cW\mathbf1_L$. Hence every row of W must sum to one for all output coordinates to increase by c.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Smoothing width | trend resolution | trend follows noise | short changes lost |

**Strength.** The linear map is a strong transparent benchmark.

**Assumptions and limitations.** An outlier at the last observation shifts all earlier centered values and the level added back. The last centered value stays zero. Avoid full-series centered smoothing.

**Time and space.** With a running mean, work is $O(L+HL)$ and weights use $O(HL)$ space.

## 6. Experiment

Apply a constant shift to the history and compare a generic linear projection to an NLinear projection.

<details>
<summary>Worked solution</summary>

The normalized forecast shift should exactly equal the applied input shift.

</details>

## 7. Problem set

1. When do the DLinear branches cancel the decomposition?
2. When does an ordinary linear map share NLinear's shift behavior?
3. Apply a constant shift to the history and compare a generic linear projection to an NLinear projection.

[Open the problem set](../notebooks/25_linear_decomposition.ipynb) · [Linear Regression on Lag Features](../notes/12_lag_regression.md) · [STL · Seasonal and Trend Decomposition Using LOESS](../notes/42_stl.md)

Further reading · [Linear baselines for long-term forecasting](https://arxiv.org/abs/2205.13504)
