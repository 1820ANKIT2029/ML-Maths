# 09.6a · STL · Seasonal and Trend Decomposition Using LOESS

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/42_stl.md) · [Lecture](../lectures/42_stl.md) · [Notebook](../notebooks/42_stl.ipynb)

### 1. The Big Picture (What & Why)

**Why does a historical trend sometimes change after the next month arrives?**

STL uses locally weighted regression (LOESS) to fit smooth curves to the trend and to observations in the same seasonal position. A centered smoother revises old estimates when new neighbors appear. This helps retrospective interpretation and matters when designing backtests.

### 2. How It Works (Intuition & Algorithm)

~~~text
Remove the current trend
     |
     v
Smooth seasonal subseries and remove low frequencies
     |
     v
Smooth the adjusted series and iterate
~~~

### 3. Visual / Diagram

![STL · Seasonal and Trend Decomposition Using LOESS · Observations and Trend](../diagrams/42_stl.svg)

A slowly rising trend coexists with alternating high and low observations.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $y,T,S,R$ | length n observation trend seasonal and remainder vectors |
| $p$ | samples per period |
| $u$ | target time |
| $X_u$ | local design with rows (1, time minus u) |
| $W_u$ | diagonal distance and robustness weights |
| $v$ | values being smoothed |

$$
y=T+S+R,\qquad \hat\beta_u=\arg\min_b(v-X_ub)^\top W_u(v-X_ub)\tag{1}
$$

Local regression fits an intercept and slope near u. Differentiating gives $X_u^\top W_u X_u\hat\beta_u=X_u^\top W_uv$. The estimate at u is the intercept because its time offset is zero. With full local rank the first coordinate vector $e_1$ selects that value.

$$
\hat v(u)=e_1^\top(X_u^\top W_uX_u)^{-1}X_u^\top W_uv,\qquad S=C-\operatorname{LowPass}(C),\qquad T=\operatorname{LOESS}(y-S)\tag{2}
$$

Smooth every p-th value of $y-T$ separately for each phase and interleave the estimates into C. A low-pass filter removes slow variation from C so the trend captures it. Iterate these updates. Robust outer iterations downweight large remainders. Refit inside each training prefix to avoid using later observations.

#### Worked example

Multiply **Local averaging** by **Adjusted values**. Predict the dimensions of **Trend estimates** and compute its top-left entry.

![Local averaging times Adjusted values gives Trend estimates](../diagrams/matrix/42_stl.svg)

$$
\begin{bmatrix}1/4&1/2&1/4&0\\0&1/4&1/2&1/4\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\\8\\8\end{bmatrix}=\begin{bmatrix}9/2\\7\end{bmatrix}\tag{3}
$$

The first entry is $(1/4)(2) + (1/2)(4) + (1/4)(8) + (0)(8)=9/2$. Symmetric local weights at equally spaced interior dates give fitted intercepts 4.5 and seven. The first estimate uses the third observation, which has yet to arrive at date two.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Seasonal span | variation across cycles | noise enters seasonality | changing seasons suppressed |

**Strength.** Allows gradual seasonal evolution.

**Assumptions and limitations.** Needs a meaningful period and enough cycles. Endpoints have asymmetric neighborhoods.

**Time and space.** With local span bounded by k and I passes a direct fixed-degree smoother takes $O(Ink)$ time and $O(n+k)$ working space.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare the last fitted trend values in a training prefix with the same dates in a retrospective fit after a jump.

**Sanity check.** Check exact additive reconstruction. Treat the later fit as a revision diagnostic only.

[Open the problem set](../notebooks/42_stl.ipynb)

### 7. Interview / Exam One-Liners & Connections

**How would you forecast after STL?**

<details>
<summary>Worked solution</summary>

Extrapolate the seasonally adjusted series using a model fitted on the prefix. Add a seasonal forecast such as the last fitted cycle and evaluate the recombined output.

</details>

**Related topics.** [Classical Additive and Multiplicative Decomposition](../notes/43_classical_decomposition.md) · [Deseasonalisation and Differencing](../notes/48_differencing.md)

Further reading · [STL decomposition](https://otexts.com/fpp3/stl.html)
