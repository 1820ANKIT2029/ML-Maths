# 09.3g · TiDE

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/23_tide.md) · [Lecture](../lectures/23_tide.md) · [Notebook](../notebooks/23_tide.ipynb)

**Syllabus coverage.** TiDE

## 1. How can a dense model use tomorrow's calendar without using tomorrow's demand?

The time-series dense encoder (TiDE) embeds the lookback, static attributes and available covariates with residual dense blocks. A temporal decoder combines each horizon's features with that date's known inputs.

![TiDE · Base path and Event scenario](../diagrams/23_tide.svg)

The two paths use identical historical targets. Only the known event flags change.

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Local rows** by **Local weights**. Predict the dimensions of **Forecast** and compute its top-left entry.

![Local rows times Local weights gives Forecast](../diagrams/matrix/23_tide.svg)

$$
\begin{bmatrix}10&0\\11&1\\12&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\4\end{bmatrix}=\begin{bmatrix}10\\15\\12\end{bmatrix}\tag{3}
$$

The first entry is $(10)(1) + (0)(4)=10$. A toy local decoder adds four to a scheduled event date. The event must be known when the prediction is issued.

### What does a local event flag contribute?

Freeze the dense path and consider a linear temporal decoder $r_h=a^\top D_h+b^\top U_{L+h}$. Increase one coordinate of the projected row $U_{L+j}$ by one unit at step $j$, treating that coordinate as the planned flag. If the raw flag goes through a projection, use $b^\top\Delta U_{L+j}$ for the change.

$$
\Delta\hat y_h=\mathbf1[h=j]b_{\rm flag}\tag{4}
$$

With coefficient four, only date j rises by four under this controlled intervention. If the event also enters the global encoder, recomputing D can change predictions at other dates as well.

## 4. Why include a linear shortcut?

A direct linear path can carry persistence and seasonal lags so the nonlinear branch can focus on residual structure.

### What if an event is uncertain?

If an event adds four units and occurs with probability one quarter, the expected uplift is one. The event contributes variance $16(0.25)(0.75)=3$ under this additive model.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Projection width | covariate capacity | lost information | large encoder |

**Strength.** Direct prediction can use different inputs at each horizon.

**Assumptions and limitations.** Realized future measurements leak information. Archive the features actually available at prediction time.

**Time and space.** A dense map from width p to d costs $O(pd)$ time and parameters. The linear shortcut adds $O(HL)$.

## 6. Experiment

Hold a base path fixed and vary the planned event flags in a simplified temporal decoder.

<details>
<summary>Worked solution</summary>

Only flagged dates change in this local example. A shared global encoder could couple them.

</details>

## 7. Problem set

1. Why include a linear shortcut?
2. What if an event is uncertain?
3. Hold a base path fixed and vary the planned event flags in a simplified temporal decoder.

[Open the problem set](../notebooks/23_tide.ipynb) · [SARIMAX](../notes/03_sarimax.md) · [DLinear and NLinear](../notes/25_linear_decomposition.md)

Further reading · [TiDE](https://arxiv.org/abs/2304.08424)
