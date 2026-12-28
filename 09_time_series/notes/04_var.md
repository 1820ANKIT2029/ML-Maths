# 09.1d · Vector Autoregression

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/04_var.md) · [Lecture](../lectures/04_var.md) · [Notebook](../notebooks/04_var.ipynb)

### 1. The Big Picture (What & Why)

**How can information in one series improve forecasts of another?**

VAR predicts a vector of measurements from earlier vectors. A rise in orders can precede a rise in shipments. Each output learns its own coefficients for both histories.

### 2. How It Works (Intuition & Algorithm)

~~~text
Stack aligned series at each date
     |
     v
Regress current vectors on past vectors
     |
     v
Feed predicted vectors into later horizons
~~~

### 3. Visual / Diagram

![Vector Autoregression · Orders and Shipments](../diagrams/04_var.svg)

A shock to orders reaches shipments one step later. The curves show a stable two-series recurrence.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $y_t$ | k measurements at time t |
| $A_j$ | k by k coefficient at lag j |
| $c$ | intercept vector |
| $p$ | lag count |
| $u_t$ | innovation vector |
| $X,Y$ | lag design and aligned response rows |

$$
y_t=c+\sum_{j=1}^p A_j y_{t-j}+u_t,\quad Y=XB+U,\quad B=[c,A_1,\ldots,A_p]^\top\tag{1}
$$

Each design row contains a one and $p$ transposed past vectors. Minimize $\|Y-XB\|_F^2$. The derivative $2X^\top(XB-Y)$ vanishes at the least-squares fit. For a zero-intercept VAR(1) with conditionally centered innovations, substitution gives $y_{T+h}=A_1^h y_T+\sum_{j=1}^h A_1^{h-j}u_{T+j}$. Conditional expectation drops the sum. For a nonzero stationary mean $\mu$, apply this recursion to $y_T-\mu$ and add $\mu$ back.

$$
X^\top X\hat B=X^\top Y,\qquad \hat y_{T+h|T}=A_1^h y_T\tag{2}
$$

For centered VAR(1) stability requires every eigenvalue of $A_1$ inside the unit circle. A shock decays in every direction exactly when $A_1^h\to0$. In a Jordan block the entries of the powers are polynomial factors times decaying powers for eigenvalues of modulus below one. A zero eigenvalue gives a nilpotent block, while an eigenvalue of modulus at least one prevents decay along an eigenvector. For higher orders apply the condition to the stacked companion transition.

#### Worked example

Multiply **Transition** by **Current vector**. Predict the dimensions of **Next mean** and compute its top-left entry.

![Transition times Current vector gives Next mean](../diagrams/matrix/04_var.svg)

$$
\begin{bmatrix}3/5&0\\2/5&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}10\\4\end{bmatrix}=\begin{bmatrix}6\\6\end{bmatrix}\tag{3}
$$

The first entry is $(3/5)(10) + (0)(4)=6$. The next vector is $(6,6)^\top$. Four of the six shipment units come from the orders channel.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Lag order | memory length | missing dynamics | too many coefficients |

**Strength.** Cross-series effects are explicit.

**Assumptions and limitations.** Align sampling dates and check stationarity. Common trends can produce misleading regressions.

**Time and space.** With r equal to $1+kp$, a dense fit costs $O(nr^2+r^3)$ and stores $O(nr+rk)$ values.

### 6. Practical Checks & Companion Notebook

**Experiment.** Propagate a one-time impulse and verify every step against a matrix power.

**Sanity check.** The second component rises after the original shock and eventually decays.

[Open the problem set](../notebooks/04_var.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can contemporaneous residual correlation create a lagged effect?**

<details>
<summary>Worked solution</summary>

It can correlate surprises at one date, but the conditional mean transmits earlier information through lag matrices. Structural shock interpretation requires more assumptions.

</details>

**Related topics.** [Vector ARMA](../notes/05_varma.md) · [Granger Causality](../notes/11_granger.md)

Further reading · [Vector autoregressions](https://www.statsmodels.org/stable/vector_ar.html)
