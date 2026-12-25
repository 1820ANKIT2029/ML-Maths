# 09.1j · Structural Time Series (Harvey)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/10_structural.md) · [Lecture](../lectures/10_structural.md) · [Notebook](../notebooks/10_structural.ipynb)

### 1. The Big Picture (What & Why)

**Can a trend curve bend without declaring a new trend at every date?**

Structural time series represent level, slope, seasonality and noise as separate stochastic components. Each component has an explicit evolution equation. The local linear trend permits gradual changes in growth.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose interpretable latent components
     |
     v
Estimate their disturbance variances
     |
     v
Filter current states and project forward
~~~

### 3. Visual / Diagram

![Structural Time Series (Harvey) · Changing level and Fixed slope](../diagrams/10_structural.svg)

A slope change after the fourth point shifts all later levels, unlike a single observation error.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $\ell_t,b_t$ | hidden level and slope |
| $x_t$ | column stacking level and slope |
| $F$ | two-state transition |
| $y_t$ | observation |
| $\eta_t,\zeta_t,\epsilon_t$ | level, slope and observation shocks |

$$
x_t=\begin{bmatrix}1&1\\0&1\end{bmatrix}x_{t-1}+\begin{bmatrix}\eta_t\\\zeta_t\end{bmatrix},\qquad y_t=[1,0]x_t+\epsilon_t\tag{1}
$$

The slope adds to the previous level before the new shocks arrive. With independent centered disturbances the h-step conditional mean uses $F^h$. Induction shows each multiplication increases its upper-right entry by one.

$$
F^h=\begin{bmatrix}1&h\\0&1\end{bmatrix},\qquad \hat y_{T+h|T}=\hat\ell_T+h\hat b_T\tag{2}
$$

Add seasonal states to the observation when justified. A period-m seasonal effect can equal the negative sum of the preceding $m-1$ effects plus a shock, separating the seasonal mean from the level. Fit component variances by Kalman innovation likelihood.

#### Worked example

Multiply **Three-step transition** by **Level and slope**. Predict the dimensions of **Projected state** and compute its top-left entry.

![Three-step transition times Level and slope gives Projected state](../diagrams/matrix/10_structural.svg)

$$
\begin{bmatrix}1&3\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}10\\2\end{bmatrix}=\begin{bmatrix}16\\2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(10) + (3)(2)=16$. The level moves to sixteen after three steps. Expected slope remains two because future slope disturbances have mean zero.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Slope variance | trend flexibility | missed bends | erratic projections |

**Strength.** Disturbances distinguish persistent changes from noise.

**Assumptions and limitations.** Short series can struggle to identify several variance components. Use filtered states at forecast time.

**Time and space.** For fixed two-state dynamics filtering is linear in n and needs constant current storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare horizon variance contributed by level and slope shocks of the same size, holding the initial state fixed.

**Sanity check.** The slope contribution starts at zero and eventually dominates the linear level uncertainty.

[Open the problem set](../notebooks/10_structural.ipynb)

### 7. Interview / Exam One-Liners & Connections

**What happens when both state disturbances vanish?**

<details>
<summary>Worked solution</summary>

Given an initial state the trajectory is a straight line. Measurement noise can still obscure it.

</details>

**Related topics.** [State Space Models and Kalman Inference](../notes/09_kalman.md) · [STL · Seasonal and Trend Decomposition Using LOESS](../notes/42_stl.md)

Further reading · [Unobserved components](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.structural.UnobservedComponents.html)
