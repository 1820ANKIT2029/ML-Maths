# 09.1e · Vector ARMA

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/05_varma.md) · [Lecture](../lectures/05_varma.md) · [Notebook](../notebooks/05_varma.ipynb)

### 1. The Big Picture (What & Why)

**How can a surprise influence tomorrow directly and also through today's measurements?**

Vector autoregressive moving average (VARMA) modeling combines a vector autoregression with lagged innovations. A sensor shock can propagate through measured states and produce a separate short-lived correction.

### 2. How It Works (Intuition & Algorithm)

~~~text
Estimate a joint dynamic model
     |
     v
Recover the latest innovation from the past
     |
     v
Use zero means for future innovations
~~~

### 3. Visual / Diagram

![Vector ARMA · AR only and AR plus MA](../diagrams/05_varma.svg)

A lag-one innovation coefficient of 0.3 increases the second point. Later steps decay at the same rate.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Joined maps** by **State and error**. Predict the dimensions of **Next mean** and compute its top-left entry.

![Joined maps times State and error gives Next mean](../diagrams/matrix/05_varma.svg)

$$
\begin{bmatrix}1/2&0&3/10&0\\0&2/5&0&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\5\\2\\-1\end{bmatrix}=\begin{bmatrix}13/5\\9/5\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(4) + (0)(5) + (3/10)(2) + (0)(-1)=13/5$. Concatenating $A$ and $M$ puts the two contributions in one product. The forecast is $(2.6,1.8)^\top$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| MA order | shock memory | residual dependence | identification problems |

**Strength.** Short shock dynamics can avoid many AR lags.

**Assumptions and limitations.** Nearly canceling factors make parameters hard to estimate. Compare simpler VAR fits.

**Time and space.** A VARMA(1,1) recursion costs $O(nk^2)$ for fixed matrices with $O(k^2)$ storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare responses under reinforcement and exact cancellation of the AR path.

**Sanity check.** Under cancellation the initial impulse remains, followed by zeros.

[Open the problem set](../notebooks/05_varma.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why does cancellation matter?**

<details>
<summary>Worked solution</summary>

If $M=-A$, all later shock responses vanish. With stationary initialization the process is white noise for many different values of $A$.

</details>

**Related topics.** [Vector Autoregression](../notes/04_var.md) · [State Space Models and Kalman Inference](../notes/09_kalman.md)

Further reading · [VARMAX representation and identification](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.varmax.VARMAX.html)
