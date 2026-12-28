# 09.3i · DLinear and NLinear

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/25_linear_decomposition.md) · [Lecture](../lectures/25_linear_decomposition.md) · [Notebook](../notebooks/25_linear_decomposition.ipynb)

### 1. The Big Picture (What & Why)

**What can a direct linear map do before we add attention?**

DLinear separates a history into a moving trend and a remainder and gives each its own forecast map. NLinear subtracts the last value, forecasts offsets and adds the level back.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose a fixed lookback
     |
     v
Split into trend and residual or subtract the last value
     |
     v
Predict all horizons together
~~~

### 3. Visual / Diagram

![DLinear and NLinear · History and Reference level](../diagrams/25_linear_decomposition.svg)

NLinear uses the last visible level as the reference. It does not use the future mean.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Centering map** by **Lookback**. Predict the dimensions of **Offsets** and compute its top-left entry.

![Centering map times Lookback gives Offsets](../diagrams/matrix/25_linear_decomposition.svg)

$$
\begin{bmatrix}1&0&-1\\0&1&-1\\0&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\6\\4\end{bmatrix}=\begin{bmatrix}-1\\2\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3) + (0)(6) + (-1)(4)=-1$. The last observation is four. Subtracting it gives minus one, two and zero. A forecast of zero offset repeats four.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Smoothing width | trend resolution | trend follows noise | short changes lost |

**Strength.** The linear map is a strong transparent benchmark.

**Assumptions and limitations.** An outlier at the last observation shifts all earlier centered values and the level added back. The last centered value stays zero. Avoid full-series centered smoothing.

**Time and space.** With a running mean, work is $O(L+HL)$ and weights use $O(HL)$ space.

### 6. Practical Checks & Companion Notebook

**Experiment.** Apply a constant shift to the history and compare a generic linear projection to an NLinear projection.

**Sanity check.** The normalized forecast shift should exactly equal the applied input shift.

[Open the problem set](../notebooks/25_linear_decomposition.ipynb)

### 7. Interview / Exam One-Liners & Connections

**When do the DLinear branches cancel the decomposition?**

<details>
<summary>Worked solution</summary>

If the two maps coincide, their combined action is simply $Wx+b$ for every choice of the smoother.

</details>

**Related topics.** [Linear Regression on Lag Features](../notes/12_lag_regression.md) · [STL · Seasonal and Trend Decomposition Using LOESS](../notes/42_stl.md)

Further reading · [Linear baselines for long-term forecasting](https://arxiv.org/abs/2205.13504)
