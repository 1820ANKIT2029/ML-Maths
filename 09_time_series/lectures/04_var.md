# 09.1d · Vector Autoregression

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/04_var.md) · [Lecture](../lectures/04_var.md) · [Notebook](../notebooks/04_var.ipynb)

**Syllabus coverage.** VAR

## 1. How can information in one series improve forecasts of another?

VAR predicts a vector of measurements from earlier vectors. A rise in orders can precede a rise in shipments. Each output learns its own coefficients for both histories.

![Vector Autoregression · Orders and Shipments](../diagrams/04_var.svg)

A shock to orders reaches shipments one step later. The curves show a stable two-series recurrence.

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Transition** by **Current vector**. Predict the dimensions of **Next mean** and compute its top-left entry.

![Transition times Current vector gives Next mean](../diagrams/matrix/04_var.svg)

$$
\begin{bmatrix}3/5&0\\2/5&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}10\\4\end{bmatrix}=\begin{bmatrix}6\\6\end{bmatrix}\tag{3}
$$

The first entry is $(3/5)(10) + (0)(4)=6$. The next vector is $(6,6)^\top$. Four of the six shipment units come from the orders channel.

### How does uncertainty move between variables?

For a zero-intercept VAR(1), apply the transition A twice. Assume innovations are independent across dates with identity covariance. The horizon-two error is the sum of a propagated shock and a fresh one.

$$
e_2=Au_{T+1}+u_{T+2},\qquad \operatorname{Cov}(e_2)=AA^\top+I\tag{4}
$$

With the worked transition matrix, the off-diagonal covariance is $0.6(0.4)+0(0.5)=0.24$. An earlier common driver can generate correlated errors even under independent contemporaneous shocks.

## 4. Can contemporaneous residual correlation create a lagged effect?

It can correlate surprises at one date, but the conditional mean transmits earlier information through lag matrices. Structural shock interpretation requires more assumptions.

### What is the two-step response to a unit order shock?

Multiplying $(1,0)^\top$ twice gives $(0.36,0.44)^\top$. The shipment response is $0.4(0.6)+0.5(0.4)$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Lag order | memory length | missing dynamics | too many coefficients |

**Strength.** Cross-series effects are explicit.

**Assumptions and limitations.** Align sampling dates and check stationarity. Common trends can produce misleading regressions.

**Time and space.** With r equal to $1+kp$, a dense fit costs $O(nr^2+r^3)$ and stores $O(nr+rk)$ values.

## 6. Experiment

Propagate a one-time impulse and verify every step against a matrix power.

<details>
<summary>Worked solution</summary>

The second component rises after the original shock and eventually decays.

</details>

## 7. Problem set

1. Can contemporaneous residual correlation create a lagged effect?
2. What is the two-step response to a unit order shock?
3. Propagate a one-time impulse and verify every step against a matrix power.

[Open the problem set](../notebooks/04_var.ipynb) · [Vector ARMA](../notes/05_varma.md) · [Granger Causality](../notes/11_granger.md)

Further reading · [Vector autoregressions](https://www.statsmodels.org/stable/vector_ar.html)
