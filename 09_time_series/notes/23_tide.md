# 09.3g · TiDE

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/23_tide.md) · [Lecture](../lectures/23_tide.md) · [Notebook](../notebooks/23_tide.ipynb)

### 1. The Big Picture (What & Why)

**How can a dense model use tomorrow's calendar without using tomorrow's demand?**

The time-series dense encoder (TiDE) embeds the lookback, static attributes and available covariates with residual dense blocks. A temporal decoder combines each horizon's features with that date's known inputs.

### 2. How It Works (Intuition & Algorithm)

~~~text
Project dynamic covariates
     |
     v
Encode the available history and attributes
     |
     v
Decode each horizon with its calendar features
~~~

### 3. Visual / Diagram

![TiDE · Base path and Event scenario](../diagrams/23_tide.svg)

The two paths use identical historical targets. Only the known event flags change.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x$ | L target observations |
| $U$ | projected covariate rows |
| $s$ | static attributes |
| $z$ | dense encoded vector |
| $D$ | H decoded rows |
| $W$ | H by L residual projection |

$$
z=f([x;s;\operatorname{vec}(U)]),\quad D=g(z),\qquad \hat y_h=(Wx)_h+r([D_{h:},U_{L+h,:}])\tag{1}
$$

The feature projection reduces the width of the covariates before flattening. The encoder $f$ and decoder $g$ share information across horizons. The local decoder $r$ also sees the matching future row. For squared loss hold the nonlinear branch fixed while differentiating the shortcut.

$$
L_{\rm fit}=\frac{\|\hat y-y\|^2}{2H},\qquad \nabla_W L_{\rm fit}=(\hat y-y)x^\top/H\tag{2}
$$

Since $\partial\hat y_h/\partial W_{ij}=\mathbf1[h=i]x_j$, the derivative of the mean half-squared loss is $(\hat y_i-y_i)x_j/H$ for weight $W_{ij}$. Future covariates can also affect the global encoding, so changing one date need not alter only one output.

#### Worked example

Multiply **Local rows** by **Local weights**. Predict the dimensions of **Forecast** and compute its top-left entry.

![Local rows times Local weights gives Forecast](../diagrams/matrix/23_tide.svg)

$$
\begin{bmatrix}10&0\\11&1\\12&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\4\end{bmatrix}=\begin{bmatrix}10\\15\\12\end{bmatrix}\tag{3}
$$

The first entry is $(10)(1) + (0)(4)=10$. A toy local decoder adds four to a scheduled event date. The event must be known when the prediction is issued.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Projection width | covariate capacity | lost information | large encoder |

**Strength.** Direct prediction can use different inputs at each horizon.

**Assumptions and limitations.** Realized future measurements leak information. Archive the features actually available at prediction time.

**Time and space.** A dense map from width p to d costs $O(pd)$ time and parameters. The linear shortcut adds $O(HL)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Hold a base path fixed and vary the planned event flags in a simplified temporal decoder.

**Sanity check.** Only flagged dates change in this local example. A shared global encoder could couple them.

[Open the problem set](../notebooks/23_tide.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why include a linear shortcut?**

<details>
<summary>Worked solution</summary>

A direct linear path can carry persistence and seasonal lags so the nonlinear branch can focus on residual structure.

</details>

**Related topics.** [SARIMAX](../notes/03_sarimax.md) · [DLinear and NLinear](../notes/25_linear_decomposition.md)

Further reading · [TiDE](https://arxiv.org/abs/2304.08424)
