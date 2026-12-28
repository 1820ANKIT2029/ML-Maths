# 09.1i · State Space Models and Kalman Inference

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/09_kalman.md) · [Lecture](../lectures/09_kalman.md) · [Notebook](../notebooks/09_kalman.ipynb)

**Syllabus coverage.** State Space Models (Kalman Filter / Smoother)

## 1. How should a noisy sensor reading change a prediction?

A Kalman filter combines a predicted hidden state with the latest measurement. A smoother revisits earlier states using later observations. Only the filter is available in real time at each date.

![State Space Models and Kalman Inference · Noisy observation and Filtered at half gain](../diagrams/09_kalman.svg)

With gain one half, the filtered state splits the difference between the old estimate and each reading.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x_t,y_t$ | state and observation columns |
| $F,H$ | transition and measurement matrices |
| $Q,R$ | process and measurement noise covariances |
| $m,P$ | state estimate and covariance |
| $K$ | Kalman gain |

$$
x_t=Fx_{t-1}+w_t,\quad y_t=Hx_t+v_t,\quad m^-=Fm_{t-1},\quad P^-=FP_{t-1}F^\top+Q\tag{1}
$$

Assume a Gaussian initial state independent of all noise, and mutually independent zero-mean Gaussian noises $w_t,v_t$ with covariances $Q,R$. The innovation $e=y_t-Hm^-$ has covariance $S=HP^-H^\top+R$. Its cross-covariance with the state error is $P^-H^\top$. Orthogonality of the updated error to the innovation requires $KS=P^-H^\top$.

$$
K=P^-H^\top S^{-1},\quad m_t=m^-+Ke,\qquad P_t=(I-KH)P^-\tag{2}
$$

Assuming nonsingular $S$, the corrected error $a-Ke$ for $a=x_t-m^-$ is uncorrelated with $e$, hence independent of it under joint Gaussianity. Its covariance is $P^- - KHP^- - P^-H^\top K^\top + KSK^\top=(I-KH)P^-$. Solve for the gain numerically. Given data through $t$, the cross-covariance of $x_t,x_{t+1}$ is $P_tF^\top$. Repeating the Gaussian conditioning step on $x_{t+1}$ gives a gain $J_t$ for an invertible next prior covariance. Given the next state, later observations supply no additional information about $x_t$. Averaging this conditional mean over the smoothed next state yields the Rauch–Tung–Striebel recursion with $J_t=P_tF^\top(P^-_{t+1})^{-1}$ and $m_{t|T}=m_t+J_t(m_{t+1|T}-m^-_{t+1})$ backward from the final filtered state. It changes past estimates after seeing the future.

## 3. A worked example

Multiply **Gain** by **Innovation**. Predict the dimensions of **Correction** and compute its top-left entry.

![Gain times Innovation gives Correction](../diagrams/matrix/09_kalman.svg)

$$
\begin{bmatrix}4/5&0\\0&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}5\\-5\end{bmatrix}=\begin{bmatrix}4\\-1\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(5) + (0)(-5)=4$. The two state corrections are four and minus one. The second measurement has less influence because its gain is smaller.

### Why does the gain depend on both noise sources?

For independent scalar prior and measurement errors with variances P and R, take a fraction k of the innovation. The new error is a weighted combination of the two errors.

$$
V(k)=(1-k)^2P+k^2R,\qquad V'(k)=2k(P+R)-2P\tag{4}
$$

Setting the derivative to zero gives $k=P/(P+R)$. If P is four and R is one, move 80 percent of the distance to the measurement. The resulting variance is 0.8.

## 4. When does the gain approach one?

For direct scalar readings $K=P^-/(P^-+R)$. As $R$ tends to zero with fixed positive prior variance the observation dominates.

### How much uncertainty remains?

With prior variance four and measurement variance one, gain is 0.8. Posterior variance is $(1-0.8)4=0.8$, lower than either individual variance.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Measurement variance | sensor uncertainty | tracks noise | ignores real changes |

**Strength.** Covariance quantifies residual uncertainty.

**Assumptions and limitations.** Wrong dynamics can create overconfident estimates. Check innovations and never score a smoother as a live forecast.

**Time and space.** At comparable state and observation width d, dense filtering takes $O(nd^3)$ work and $O(d^2)$ current storage. Smoothing typically stores $O(nd^2)$.

## 6. Experiment

Filter a random walk and implement a backward smoother. Change the final observation and inspect earlier estimates.

<details>
<summary>Worked solution</summary>

The last observation can revise earlier smoothed values but must leave earlier filtered states unchanged.

</details>

## 7. Problem set

1. When does the gain approach one?
2. How much uncertainty remains?
3. Filter a random walk and implement a backward smoother. Change the final observation and inspect earlier estimates.

[Open the problem set](../notebooks/09_kalman.ipynb) · [Structural Time Series (Harvey)](../notes/10_structural.md) · [Granger Causality](../notes/11_granger.md)

Further reading · [State space models and filtering](https://www.statsmodels.org/stable/statespace.html)
