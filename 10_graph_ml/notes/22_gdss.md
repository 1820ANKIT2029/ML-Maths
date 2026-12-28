# 10.4e · GDSS · Joint Graph Score Diffusion

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/22_gdss.md) · [Lecture](../lectures/22_gdss.md) · [Notebook](../notebooks/22_gdss.ipynb)

### 1. The Big Picture (What & Why)

**How can a generator denoise connectivity and node attributes together?**

Graph diffusion via stochastic differential equations (GDSS) corrupts continuous versions of both node features and edge values. Two learned score functions use the entire noisy graph to guide small reverse steps. This lets features and connectivity inform each other.

### 2. How It Works (Intuition & Algorithm)

~~~text
Add Gaussian noise to features and independent edge coordinates
      |
      v
Learn two conditional score fields from noisy graph pairs
      |
      v
Integrate backward and discretize the final graph
~~~

### 3. Visual / Diagram

![GDSS · Joint Graph Score Diffusion · Both scores receive X and A at the same noise level. The feature update can depend on edges and the edge update can depend on features.](../diagrams/22_gdss.svg)

Both scores receive X and A at the same noise level. The feature update can depend on edges and the edge update can depend on features.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X,A$ | node features and symmetric adjacency |
| $Y$ | either feature matrix or vector of upper-triangle edges |
| $t$ | continuous noise time |
| $f_Y,g_Y$ | forward drift and scalar noise scale |
| $W_Y$ | Brownian motion |
| $s_Y$ | partial score with respect to Y |

$$
dY=f_Y(Y,t)\,dt+g_Y(t)\,dW_Y,\qquad s_Y=\nabla_Y\log p_t(X,A)\tag{1}
$$

The forward noises can be independent while the joint noisy density $p_t$ remains coupled through the data. For a Gaussian perturbation $Y_t=a_tY_0+b_t\epsilon$, where a scales the clean data, b is positive and $\epsilon$ is standard normal, differentiating the conditional log density gives the target $-\epsilon/b_t$.

$$
L=E\sum_{Y\in\{X,A\}}\lambda_Y(t)\|s_{\theta,Y}(X_t,A_t,t)+\epsilon_Y/b_{Y,t}\|^2,\quad dY=[f_Y-g_Y^2s_{\theta,Y}]dt+g_Yd\bar W_Y\tag{2}
$$

Positive weights $\lambda_Y$ balance noise levels. Write $u=(X_t,A_t)$ and let $k_t(u\mid c)$ be the independent Gaussian corruption kernel given the clean graph $c$. Differentiating $p_t(u)=\int k_t(u\mid c)\,dP_0(c)$ under the integral and dividing by $p_t(u)>0$ gives

$$
\nabla_Y\log p_t(u)=\int \nabla_Y\log k_t(u\mid c)\,\frac{k_t(u\mid c)}{p_t(u)}\,dP_0(c)
=E[-\epsilon_Y/b_{Y,t}\mid u,t].
$$

At fixed $u,t$, expanding the squared loss around this conditional mean gives the squared deviation from the mean plus a constant. The cross term vanishes because the centered target has zero conditional expectation. Thus the population minimizer is the partial score of the joint noisy density. In the reverse equation time decreases and $\bar W$ supplies reverse noise. Reflect independent edge coordinates to maintain symmetry and keep self-edges excluded.

#### Worked example

Multiply **Negative precision** by **Noisy coordinates**. Predict the shape of **Joint score** and compute its top-left entry.

![Negative precision times Noisy coordinates gives Joint score](../diagrams/matrix/22_gdss.svg)

$$
\begin{bmatrix}-2&1\\1&-2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}-2\\1\end{bmatrix}\tag{3}
$$

The first entry is $(-2)(1) + (1)(0)=-2$. For a centered Gaussian feature-edge pair with this negative inverse covariance, the score is (-2,1). Even though the edge coordinate is zero, the correlated feature shifts its score. Inverting the precision gives covariance $\tfrac13\left[\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right]$. Thus each marginal has variance $2/3$ and score $-3y/2$. Simply deleting the off-diagonals of the precision would give the wrong marginal variance.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Reverse steps | discretization accuracy | large numerical error | expensive sampling |

**Strength.** Coupled updates preserve cross-variable information.

**Assumptions and limitations.** Continuous edges need a final decoding rule. A symmetric diagonal-free matrix can still be an invalid sample.

**Time and space.** For S steps and paired network cost C, sampling takes $O(SC)$ work. Dense edge state needs $O(n^2)$ memory.

### 6. Practical Checks & Companion Notebook

**Experiment.** Use an analytic Gaussian score to compare coupled and independent coordinates. Trace a deterministic score step without Brownian noise.

**Sanity check.** The initially zero edge coordinate should respond only in the coupled example. This tests the drift direction rather than a full sampler.

[Open the problem set](../notebooks/22_gdss.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why is the sign of the reverse step easy to mix up?**

<details>
<summary>Worked solution</summary>

The displayed drift multiplies negative dt. With zero forward drift, the deterministic part points along the score as time decreases.

</details>

**Related topics.** [DiGress · Discrete Graph Diffusion](../notes/23_digress.md) · [MolGAN](../notes/20_molgan.md)

Further reading · [GDSS](https://arxiv.org/abs/2202.02514)
