# 09.1e · Vector ARMA

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/05_varma.md) · [Lecture](../lectures/05_varma.md) · [Notebook](../notebooks/05_varma.ipynb)

**Syllabus coverage.** VARMA

## 1. How can a surprise influence tomorrow directly and also through today's measurements?

Vector autoregressive moving average (VARMA) modeling combines a vector autoregression with lagged innovations. A sensor shock can propagate through measured states and produce a separate short-lived correction.

![Vector ARMA · AR only and AR plus MA](../diagrams/05_varma.svg)

A lag-one innovation coefficient of 0.3 increases the second point. Later steps decay at the same rate.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $y_t$ | k centered observations |
| $A,M$ | k by k AR and MA matrices |
| $u_t$ | white vector innovation |
| $\Sigma$ | innovation covariance |
| $\Psi_j$ | response to a shock j steps earlier |

$$
y_t=Ay_{t-1}+u_t+Mu_{t-1},\qquad u_t=y_t-Ay_{t-1}-Mu_{t-1}\tag{1}
$$

For this VARMA(1,1) convention a known shock appears once through $A$ and once through $M$ at the next date. Hence $\Psi_1=A+M$. For $j\ge2$ the MA term no longer contains that shock directly, giving $\Psi_j=A\Psi_{j-1}$. Assume $u_T$ is recovered from the initialized recursion and future innovations have conditional mean zero. Then

$$
\Psi_0=I,\qquad \Psi_j=A^{j-1}(A+M)\quad(j\ge1),\qquad \hat y_{T+1|T}=Ay_T+Mu_T\tag{2}
$$

Fit by innovation likelihood with a specified initialization. For fixed Gaussian covariance the quadratic cost sums $u_t^\top\Sigma^{-1}u_t$. Stable AR and invertible MA dynamics do not alone guarantee unique multivariate parameters. Impose identifying restrictions.

## 3. A worked example

Multiply **Joined maps** by **State and error**. Predict the dimensions of **Next mean** and compute its top-left entry.

![Joined maps times State and error gives Next mean](../diagrams/matrix/05_varma.svg)

$$
\begin{bmatrix}1/2&0&3/10&0\\0&2/5&0&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\5\\2\\-1\end{bmatrix}=\begin{bmatrix}13/5\\9/5\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(4) + (0)(5) + (3/10)(2) + (0)(-1)=13/5$. Concatenating $A$ and $M$ puts the two contributions in one product. The forecast is $(2.6,1.8)^\top$.

### Can two parameter pairs produce the same law?

Set the moving-average matrix $M=-A$. Subtract the current innovation from both sides. Denote the remainder by $v_t=y_t-u_t$.

$$
v_t=A(y_{t-1}-u_{t-1})=Av_{t-1}=A^tv_0\tag{4}
$$

For stable $A$ and stationary finite-variance initialization, $E\|v_t\|^2=E\|v_0\|^2\le\|A^t\|_2^2 E\|v_0\|^2$. As $A^t\to0$ this forces $v_t=0$ almost surely. Both $A=0$ and $A=0.5I$ give the same white noise law when paired with their negatives. This motivates identification constraints.

## 4. Why does cancellation matter?

If $M=-A$, all later shock responses vanish. With stationary initialization the process is white noise for many different values of $A$.

### What is the two-step forecast covariance?

The new errors are $u_{T+2}+(A+M)u_{T+1}$. With conditional covariance $\Sigma$ at each step and zero cross-covariance, this gives $\Sigma+(A+M)\Sigma(A+M)^\top$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| MA order | shock memory | residual dependence | identification problems |

**Strength.** Short shock dynamics can avoid many AR lags.

**Assumptions and limitations.** Nearly canceling factors make parameters hard to estimate. Compare simpler VAR fits.

**Time and space.** A VARMA(1,1) recursion costs $O(nk^2)$ for fixed matrices with $O(k^2)$ storage.

## 6. Experiment

Compare responses under reinforcement and exact cancellation of the AR path.

<details>
<summary>Worked solution</summary>

Under cancellation the initial impulse remains, followed by zeros.

</details>

## 7. Problem set

1. Why does cancellation matter?
2. What is the two-step forecast covariance?
3. Compare responses under reinforcement and exact cancellation of the AR path.

[Open the problem set](../notebooks/05_varma.ipynb) · [Vector Autoregression](../notes/04_var.md) · [State Space Models and Kalman Inference](../notes/09_kalman.md)

Further reading · [VARMAX representation and identification](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.varmax.VARMAX.html)
