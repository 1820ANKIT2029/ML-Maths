# 11.2b · Monte Carlo Dropout

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/09_mc_dropout.md) · [Lecture](../lectures/09_mc_dropout.md) · [Notebook](../notebooks/09_mc_dropout.ipynb)

### 1. The Big Picture (What & Why)

**How can a dropout-trained network produce an uncertainty estimate at prediction time?**

Monte Carlo dropout keeps dropout masks random during repeated predictions. Each mask selects a different subnetwork. Averaging the resulting predictions gives a point estimate and their disagreement supplies an approximate uncertainty signal.

### 2. How It Works (Intuition & Algorithm)

~~~text
Train with dropout
      |
      v
Draw fresh masks for repeated forward passes
      |
      v
Estimate predictive means and covariance
~~~

### 3. Visual / Diagram

![Monte Carlo Dropout · The middle unit is dropped. Active units are scaled by the reciprocal keep probability. A different pass can retain a different pair.](../diagrams/09_mc_dropout.svg)

The middle unit is dropped. Active units are scaled by the reciprocal keep probability. A different pass can retain a different pair.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $h$ | hidden vector of width d |
| $q$ | keep probability greater than zero |
| $m$ | independent Bernoulli masks |
| $W$ | k by d output weights |
| $Y$ | S by k sampled predictions |
| $J$ | centering matrix |

$$
z=W\operatorname{diag}(m/q)h,\quad E[z]=Wh,\quad \operatorname{Cov}(z)=\frac{1-q}{q}W\operatorname{diag}(h^2)W^\top\tag{1}
$$

For each unit $E[m_j/q]=1$ and $\operatorname{Var}(m_j/q)=(1-q)/q$. Independence removes off-diagonal mask covariances and the linear map propagates them to outputs. The mean identity is exact at this linear readout. A nonlinear network generally needs Monte Carlo averaging.

$$
\bar y=Y^\top\mathbf1/S,\qquad J=I-\mathbf1\mathbf1^\top/S,\quad \hat\Sigma=Y^\top JY/(S-1)\tag{2}
$$

The sample covariance uses S greater than one and estimates variability across masks. During prediction keep batch normalization on frozen statistics and activate dropout layers only. Use training-time dropout rates. For noisy regression add conditional noise variance. Check empirical coverage on held-out cases.

#### Worked example

Multiply **Scaled mask** by **Hidden values**. Predict the shape of **Active values** and compute its top-left entry.

![Scaled mask times Hidden values gives Active values](../diagrams/matrix/09_mc_dropout.svg)

$$
\begin{bmatrix}2&0&0\\0&0&0\\0&0&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\3\\-1\end{bmatrix}=\begin{bmatrix}2\\0\\-2\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1) + (0)(3) + (0)(-1)=2$. At keep probability one half, the masked values become (2,0,-2). Their sum is zero for this pass even though the expected sum across masks is three.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Drop probability | subnetwork diversity | little disagreement | unstable or weak predictions |

**Strength.** Reuses a dropout-trained model without a second training stage.

**Assumptions and limitations.** The distribution is approximate. Many draws reduce simulation error but cannot repair miscalibration.

**Time and space.** S samples cost S forward passes. Streaming means and marginal variances require $O(k)$ state.

### 6. Practical Checks & Companion Notebook

**Experiment.** Generate many masks for a linear readout and compare empirical moments with the analytic values at several keep probabilities.

**Sanity check.** As keep probability approaches one, mask variance vanishes and the expected sum stays three.

[Open the problem set](../notebooks/09_mc_dropout.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why freeze batch normalization?**

<details>
<summary>Worked solution</summary>

Changing the batch statistics mixes uncertainty about masks with effects of the other examples in the batch and can alter running statistics.

</details>

**Related topics.** [Bayesian Neural Networks](../notes/08_bayesian_neural_networks.md) · [Deep Ensembles](../notes/10_deep_ensembles.md) · [Epistemic and Aleatoric Uncertainty](../notes/14_uncertainty.md)

Further reading · [Dropout](https://arxiv.org/abs/1506.02142) · [Uncertainty](https://arxiv.org/abs/1703.04977)
