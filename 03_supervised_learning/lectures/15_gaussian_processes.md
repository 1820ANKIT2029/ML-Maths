# 03.3c · Gaussian Processes

**Module 03** · Supervised Learning · Syllabus 3c · [Open the notebook](../notebooks/15_gaussian_processes.ipynb)  
**Prerequisite** · [Bayesian Linear Regression](08_bayesian_linear_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#condition-a-joint-gaussian-by-block-elimination) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Predict a distribution over function values. Similar inputs share information through a covariance kernel. A nearby observation usually changes the mean and reduces uncertainty.

**Why should a prediction become less certain as it moves away from observed inputs?**

![A noisy reading of 3 at zero yields a posterior mean of 2 at that location. A one-standard-deviation band narrows near the reading and widens with distance.](../diagrams/15_gaussian_processes.svg)

*The signal variance is 1 and the noise variance is 0.5. A distant input shares little covariance with the observation, so its prediction returns toward the prior mean of zero.*

## Predict a curve by describing how its values move together

A sensor is calibrated at a few settings. We expect nearby settings to have similar calibration errors. A Gaussian process (GP) describes a collection of possible functions by giving a mean at every input and a covariance for every pair. For any finite list of inputs the corresponding function values have a joint normal distribution.

### Turn distance into covariance

A common choice is the squared exponential kernel. With signal variance $s^2$ and length scale $\ell>0$,

$$
k(x,z)=s^2\exp\left(-\frac{\|x-z\|^2}{2\ell^2}\right).\tag{1}
$$

At zero distance the covariance is $s^2$. At one length scale it is about $0.607s^2$. At three length scales it is about $0.011s^2$. A large $\ell$ makes a single observation influential over a wider region.

### A single observation teaches two things

Suppose the prior mean is zero, the signal variance is one and an observation at zero has noise variance $\sigma^2$. For a new location $t$ let $r=k(t,0)$. The conditional mean and latent variance are

$$
m(t)=\frac{r}{1+\sigma^2}y,\qquad v(t)=1-\frac{r^2}{1+\sigma^2}.\tag{2}
$$

A nearby measurement pulls the prediction toward its value and reduces uncertainty. A noisy measurement does less of both. Far away the mean returns to zero and variance to one under this kernel. In the general formula $K$ is the matrix of training covariances, $k_*$ is the column of training-to-query covariances and $k_{**}$ is prior variance at the query. The notebook's larger fit normalizes the response, so its prior center is the training mean in original units.

## Matrix form

For a zero-mean GP, $K$ is the $n\times n$ training covariance, $K_*$ the $n\times q$ training-to-query covariance and $K_{**}$ the $q\times q$ query covariance. Add independent noise variance $\sigma^2$ to the training diagonal.

$$
C=K+\sigma^2 I_n,\quad \begin{bmatrix}y\\f_*\end{bmatrix}\sim\mathcal N\left(0,\begin{bmatrix}C&K_*\\K_*^\top&K_{**}\end{bmatrix}\right)\tag{3}
$$

$$
m_*=K_*^\top C^{-1}y,\qquad V_*=K_{**}-K_*^\top C^{-1}K_*\tag{4}
$$

Solve $Cu=y$ and $CB=K_*$. The posterior mean becomes $K_*^\top u$ and the reduction from prior variance is $K_*^\top B$. The one-point example below uses a different query from the observation in the figure.

### Derive the posterior by removing the predictable part

A zero-mean Gaussian process places a joint Gaussian on function values with covariance $K_{ij}=k(x_i,x_j)$. Add independent zero-mean Gaussian observation noise of variance $\sigma^2$. Assume $C=K+\sigma^2I$ is invertible, guaranteed when $\sigma^2>0$ because $K$ is positive semidefinite.

For a single latent test value define $r=f_*-a^\top y$, where $a$ is a new $n$-vector of prediction weights. Its cross-covariance $\operatorname{Cov}(y,r)$ is $k_*-Ca$.

Choose $a=C^{-1}k_*$ so the covariance vanishes. Joint Gaussianity implies independence. Expand $\operatorname{Var}(r)=k_{**}-2a^\top k_*+a^\top Ca$ and substitute $Ca=k_*$ to obtain the conditional variance. Add $\sigma^2$ for a noisy future observation.

For a decaying kernel, distant points recover the prior.

$$
m_*=k_*^\top C^{-1}y,\quad v_*=k_{**}-k_*^\top C^{-1}k_*,\quad C=K+\sigma^2 I\tag{5}
$$

## Worked matrix example

$$
\operatorname{Cov}\begin{pmatrix}y\\f_*\end{pmatrix}=\begin{bmatrix}1.5&0.5\\0.5&1\end{bmatrix},\qquad y=3\tag{6}
$$

$$
m_*=\frac{0.5}{1.5}(3)=1,\quad V_*=1-\frac{0.5^2}{1.5}=\frac56\tag{7}
$$

The covariance of 0.5 connects the new point to the observation. A future noisy response has variance $5/6+1/2=4/3$. Use a Cholesky solve for $C$ instead of explicitly computing its inverse.

<details>
<summary>Check the arithmetic with scalar equations</summary>

One observation $y=3$ has unit prior variance and noise variance $0.5$. With cross-covariance $0.5$ and unit test variance, $m_*=0.5(3)/1.5=1$ and $v_*=1-0.25/1.5=5/6$. A noisy response has variance $4/3$.

</details>

## Condition a joint Gaussian by block elimination

For several queries, define $A=K_*^\top C^{-1}$ of shape $q\times n$ and subtract the predictable part of $f_*$ by setting $u=f_*-Ay$. This is an ordinary linear transformation of the joint Gaussian vector.

$$
\begin{bmatrix}y\\u\end{bmatrix}
=\underbrace{\begin{bmatrix}I_n&0\\-A&I_q\end{bmatrix}}_{T}
\begin{bmatrix}y\\f_*\end{bmatrix}.\tag{8}
$$

Compute the transformed covariance. The lower left block is $K_*^\top-AC=0$. Symmetry forces the upper right block to vanish as well.

$$
T\begin{bmatrix}C&K_*\\K_*^\top&K_{**}\end{bmatrix}T^\top
=\begin{bmatrix}C&0\\0&K_{**}-K_*^\top C^{-1}K_*\end{bmatrix}.\tag{9}
$$

Joint Gaussianity makes $u$ independent of $y$. Given $y$, the random part of $f_*=Ay+u$ is exactly $u$. Its covariance, called the Schur complement of $C$, must be positive semidefinite. With fixed kernel and noise parameters the uncertainty depends on measurement locations and noise, even before we see the observed values.

**Stable algorithm.** Factor $C=LL^\top$, solve $Lz=y$ and $LV=K_*$. Then $m_*=V^\top z$ and the covariance is $K_{**}-V^\top V$. This uses triangular solves rather than forming a dense inverse.

### Trace one matrix entry

![Eliminate the covariance with the measurement. Transform T (2 by 2) times Joint covariance (2 by 2) gives First product (2 by 2). Row 2, column 1 gives 0.](../diagrams/matrix/15_gaussian_processes.svg)

The zero shows that the residual is uncorrelated with y. Multiplication on the right by the transpose of T completes the covariance transformation.

## Further analysis

**What is gained by measuring the same location again?**

A latent function value has prior variance one. Each measurement adds independent zero-mean Gaussian noise with variance two. Derive the remaining variance after m repeated measurements at that location.

With $m$ measurements the covariance matrix is $K=\mathbf1\mathbf1^\top+2I_m$. The cross covariance of the latent value with the measurements is $\mathbf1$. Since $K\mathbf1=(m+2)\mathbf1$, conditioning gives

$$
\operatorname{Var}(f\mid y)=1-\mathbf1^\top K^{-1}\mathbf1=1-\frac{m}{m+2}=\frac{1}{1+m/2}.\tag{10}
$$

Information increases by one half per independent reading. Latent variance tends to zero, but another measurement still carries noise variance two.

**Implementation problem.** Build the covariance of repeated observations. Compare Gaussian conditioning against scalar precision addition for several sample sizes.

[Companion problem set](../notebooks/15_gaussian_processes.ipynb) · [Study note](../notes/15_gaussian_processes.md#problems)

**Connection to [Bayesian Linear Regression](08_bayesian_linear_regression.md).** How does adding one observation to a scalar coefficient model reproduce the same uncertainty calculation?

## Quick revision

**What to remember.** Kernel similarity determines how much an observation changes both the predicted mean and uncertainty.

**Recall.** If the observed target doubles, does the posterior variance double?

<details>
<summary>Check your answer</summary>

No. With fixed kernel and noise parameters, the covariance formula does not contain $y$. The zero-prior-mean prediction doubles.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/15_gaussian_processes.ipynb)

## Notebook experiment

With only one observation, can enlarging the length scale change the posterior mean at the observed point?

<details>
<summary>How to interpret the experiment</summary>

Both means are 2 at zero, where the covariance is one for either length scale. The curves and uncertainty bands differ away from that observation. The bands represent latent function uncertainty.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{11}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn kernel matrices and posterior weights using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. The optimizer is disabled to keep the candidate length scales distinct. Look at the uncertainty band beyond the training inputs.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider Gaussian distributions over functions. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{12}
$$

</details>

## Cost and failure modes

Cholesky takes $O(n^3)$ time and $O(n^2)$ memory. Use solves and diagonal jitter for near-duplicate rows. Inspect interval coverage on validation data. A very long length scale smooths away genuine bends. For large samples consider finite basis functions.

## Check your understanding

1. Show that the posterior variance at the training location tends to zero as noise vanishes.
2. Add a second observation at the same input and check the change in posterior variance. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

At the observed point with prior variance $k>0$, the latent variance is $k-k^2/(k+\sigma^2)=k\sigma^2/(k+\sigma^2)$. It tends to zero as $\sigma^2$ tends to zero.

</details>

[Compare with Kernel Ridge Regression](22_kernel_ridge.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
