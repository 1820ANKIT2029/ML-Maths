# 11.3a · Gaussian Process Regression and Kriging

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/15_gp_regression.md) · [Lecture](../lectures/15_gp_regression.md) · [Notebook](../notebooks/15_gp_regression.ipynb)

**Syllabus coverage.** GP Regression (Kriging)

## 1. How can a prediction depend on all observed locations without choosing a polynomial?

A Gaussian process (GP) assigns a joint Gaussian distribution to function values at any finite collection of inputs. A covariance kernel specifies which locations should behave alike. Conditioning on measurements gives a prediction and its remaining uncertainty. With a known mean this corresponds to simple kriging.

![Gaussian Process Regression and Kriging · A unit-amplitude radial kernel and noise variance 0.25 leave latent variance 0.2 at the observation. Far away it approaches one.](../diagrams/15_gp_regression.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X,X_*$ | n training and m query rows |
| $y$ | centered observations |
| $K,K_*$ | n by n training and n by m cross-covariances |
| $K_{**}$ | m by m query covariance |
| $\sigma^2$ | independent noise variance |
| $C$ | observation covariance |

$$
C=K+\sigma^2I,\qquad \begin{bmatrix}y\\f_*\end{bmatrix}\sim\mathcal N\left(0,\begin{bmatrix}C&K_*\\K_*^\top&K_{**}\end{bmatrix}\right)\tag{1}
$$

The latent test values $f_*$ correlate with observations through $K_*$. To find a residual independent of y, set $\operatorname{Cov}(f_*-By,y)=K_*^\top-BC=0$. Solve for B. Joint normality turns this zero cross-covariance into independence. Expand the residual covariance.

$$
\mu_*=K_*^\top C^{-1}y,\qquad \Sigma_*=K_{**}-K_*^\top C^{-1}K_*,\quad \operatorname{Cov}(y_*\mid y)=\Sigma_*+\sigma^2 I\tag{2}
$$

Use Cholesky solves for C. Add the prior mean back at test locations if it was subtracted. Optimize kernel parameters on training marginal likelihood. Ordinary kriging treats a constant mean as unknown and constrains the predictor weights to sum to one. That changes the linear system.

## 3. A worked example

Multiply **Cross covariance** by **Solved coefficients**. Predict the shape of **Latent means** and compute its top-left entry.

![Cross covariance times Solved coefficients gives Latent means](../diagrams/matrix/15_gp_regression.svg)

$$
\begin{bmatrix}1&1/2\\1/2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}3/2\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (1/2)(-1)=3/2$. The query means are 1.5 and zero. At the second location positive and negative weighted contributions cancel. A zero posterior mean does not imply zero uncertainty.

### How much does one noisy reading change the prior?

Let the latent prior variance be one and observe the value two at the query location with noise variance 0.25. The cross covariance is one.

$$
\mu_*=2/1.25=1.6,\qquad \Sigma_*=1-1/1.25=0.2\tag{4}
$$

A new independent measurement has variance 0.45. Confusing these two variances produces intervals that are too narrow for actual sensor readings.

## 4. Why does latent posterior variance depend on locations but not observed values?

With hyperparameters fixed the covariance formula contains only kernel matrices and noise. Fitting those hyperparameters to data introduces indirect dependence.

### Why avoid a matrix inverse?

A Cholesky factor can solve for both the mean coefficients and covariance corrections. Reusing it saves work and reduces numerical error.

### Two distinct mean assumptions

For $C\succ0$, $B=K_*^\top C^{-1}$. The residual covariance is $K_{**}-BK_*-K_*^\top B^\top+BCB^\top$. Since $BC=K_*^\top$, the last two terms cancel.

For one query with covariance vector $k$ and unknown constant mean $m$, unbiasedness of $a^\top y$ for every $m$ requires $m\mathbf1^\top a=m$. Minimize $k_{**}-2a^\top k+a^\top Ca$ subject to $\mathbf1^\top a=1$. Adding $2\lambda(\mathbf1^\top a-1)$ and differentiating yields $Ca+\lambda\mathbf1=k$. Thus
$$
a=C^{-1}k+C^{-1}\mathbf1\frac{1-\mathbf1^\top C^{-1}k}{\mathbf1^\top C^{-1}\mathbf1}.
$$
This extra term adjusts for estimating the constant mean.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Length scale | correlation range | spiky interpolation | variation smoothed away |

**Strength.** The covariance describes joint uncertainty across queries.

**Assumptions and limitations.** Long-range behavior is controlled by the kernel and mean. A poor prior can be overconfident.

**Time and space.** Dense training costs $O(n^3)$ time and $O(n^2)$ storage. After fitting, one mean costs $O(n)$ and a variance $O(n^2)$ excluding kernel evaluation.

## 6. Experiment

Condition an RBF process on three observations using Cholesky factors. Compare standard deviations for the function and a new reading.

<details>
<summary>Worked solution</summary>

Square each standard deviation separately. Observation variance minus latent variance should equal the specified noise variance.

</details>

## 7. Problem set

1. Why does latent posterior variance depend on locations but not observed values?
2. Why avoid a matrix inverse?
3. Condition an RBF process on three observations using Cholesky factors. Compare standard deviations for the function and a new reading.

[Open the problem set](../notebooks/15_gp_regression.ipynb) · [Last-Layer Laplace](../notes/12_last_layer_laplace.md) · [Gaussian Process Classification](../notes/16_gp_classification.md) · [Gaussian Process Kernel Design](../notes/21_kernel_design.md)

Further reading · [GPML](https://gaussianprocess.org/gpml/chapters/)
