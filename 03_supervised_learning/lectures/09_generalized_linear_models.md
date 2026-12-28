# 03.1i · Generalized Linear Models (GLM)

**Module 03** · Supervised Learning · Syllabus 1i · [Open the notebook](../notebooks/09_generalized_linear_models.ipynb)  
**Prerequisite** · [Logistic Regression](05_logistic_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#one-calculation-for-three-canonical-links) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Match the response distribution and link function to the target. A GLM makes the transformed conditional mean linear. The Poisson version below models event counts over equal observation windows.

**How do we predict a nonnegative number of arrivals per hour?**

![The Poisson inverse link converts scores −log 2, 0, log 2 and twice log 2 into means of 0.5, 1, 2 and 4.](../diagrams/09_generalized_linear_models.svg)

*A score of zero gives an expected count of one. Equal changes on the horizontal axis correspond to equal ratios on the vertical axis.*

## Choose a model for the kind of outcome you have

A store counts arrivals per hour. Zero is possible, negative counts are impossible, and busy hours may vary more than quiet ones. A generalized linear model separates these properties from the features used to predict demand.

| Outcome | Distribution given the features | Mean $\mu$ | Link $g(\mu)$ |
|---|---|---|---|
| Continuous measurement | Gaussian | Any real number | $\mu$ |
| Yes or no | Bernoulli | Between zero and one | $\log(\mu/(1-\mu))$ |
| Event count | Poisson | Positive | $\log\mu$ |

The linear predictor $\eta=b+w^\top x$ is always a real number. The link takes a mean to this score. The inverse link converts the score back to an expected outcome. For counts, a score of zero means one expected event. A predicted mean of 2.4 is legitimate even though each observed count is an integer.

### Interpret a coefficient in events per hour

Hold every feature except $x_j$ fixed. A one-unit increase changes the expected count by a factor

$$
\frac{\mu(x+e_j)}{\mu(x)}=\frac{\exp(\eta+w_j)}{\exp\eta}=e^{w_j}.\tag{1}
$$

A coefficient of $\log(1.2)$ therefore means a 20% increase in the predicted mean. At a starting mean of 5 the increase is 1, while at 50 it is 10.

### Check the observation window

If an observation spans $t$ hours and the hourly rate is $e^\eta$, then $\log E[Y\mid x,t]=\log t+\eta$. The known term $\log t$ is called an offset. Without it, longer observation windows may be mistaken for higher demand. In the derivation below $\theta$ is the distribution's natural parameter, $b(\theta)$ its normalization term and $\phi$ a dispersion parameter.

## Matrix form

Let $X$ be $n\times d$ including the intercept. $w$ is a $d$-vector and $\mu$ contains $n$ positive means. For the Poisson GLM with a log link, exponentiation acts entry by entry. Use summed negative log likelihood, dropping data-only constants.

$$
\eta=Xw,\quad \mu=\exp(\eta),\quad L=\mathbf1^\top\mu-y^\top\eta\tag{2}
$$

$$
\nabla L=X^\top(\mu-y),\qquad H=X^\top\operatorname{diag}(\mu)X\tag{3}
$$

The general GLM mean is $\mu=g^{-1}(Xw)$. Here the response is Poisson with a log link, so $d\mu_i/d\eta_i=\mu_i$. This makes high-mean observations contribute more curvature.

### Derive the score from the probability model

A GLM combines an exponential-family response, a linear predictor and a link. In $\log p(y|\theta)=(y\theta-b(\theta))/a(\phi)+c(y,\phi)$, differentiating normalization under the integral gives $0=E[(Y-b'(\theta))/a(\phi)]$, hence $\mu=b'(\theta)$. For a regular family with fixed support and dispersion, differentiate $E[Y]$ under the integral again. The derivative is $E[Y(Y-\mu)]/a(\phi)=\operatorname{Var}(Y)/a(\phi)$, so $\operatorname{Var}(Y)=a(\phi)b''(\theta)$. For Poisson responses $a(\phi)=1$ and $b''(\theta)=e^\theta=\mu$.

For Poisson counts $p=e^{-\mu}\mu^y/y!$, so $\theta=\log\mu$, $b=e^\theta$.

With canonical link, negative log likelihood is $e^{x^\top w}-yx^\top w+\log(y!)$.

Differentiating gives $x(\mu-y)$ and Hessian $\mu xx^\top$.

Adding one unit to feature $j$ multiplies the mean by $e^{w_j}$.

$$
g(\mu)=x^\top w,\qquad \mu=e^{x^\top w}\quad\text{for a Poisson log link}\tag{4}
$$

## Worked matrix example

$$
X=\begin{bmatrix}1&1\\1&2\end{bmatrix},\quad w=\begin{bmatrix}0\\\log 2\end{bmatrix},\quad y=\begin{bmatrix}2\\3\end{bmatrix}\tag{5}
$$

$$
\mu=\begin{bmatrix}2\\4\end{bmatrix},\quad \nabla L=\begin{bmatrix}1&1\\1&2\end{bmatrix}\begin{bmatrix}0\\1\end{bmatrix}=\begin{bmatrix}1\\2\end{bmatrix}\tag{6}
$$

The first row fits exactly. The other row overpredicts by one, so its feature vector is the full gradient. A one-unit feature increase doubles the expected count in this model.

<details>
<summary>Check the arithmetic with scalar equations</summary>

At $x=(1,2)$ and $w=(0,\log 2)$ the expected count is 4. For observed count 3 the gradient is $(1,2)$ and loss excluding the factorial is $4-3\log 4$. An hour with twice the exposure would have mean 8 at the same rate.

</details>

## One calculation for three canonical links

For independent observations from a canonical exponential family with a common positive dispersion factor $a(\phi)$, define $\eta=Xw$ and let $b$ be the log normalizer. Up to terms constant in $w$, the summed negative log likelihood is

$$
L(w)=\frac{\mathbf1^\top b(Xw)-y^\top Xw}{a(\phi)}.\tag{7}
$$

Since $\mu_i=b'(\eta_i)$, changing $w$ by $dw$ gives $dL=(\mu-y)^\top X\,dw/a(\phi)$. Differentiate the mean once more.

$$
\nabla L=\frac{X^\top(\mu-y)}{a(\phi)},\qquad
H=\frac{X^\top\operatorname{diag}(b''(\eta_i))X}{a(\phi)}.\tag{8}
$$

| Family | $b(\eta)$ | Mean $b'(\eta)$ | Curvature factor $b''(\eta)$ |
|---|---|---|---|
| Gaussian | $\eta^2/2$ | $\eta$ | $1$ |
| Bernoulli | $\log(1+e^\eta)$ | $p=\sigma(\eta)$ | $p(1-p)$ |
| Poisson | $e^\eta$ | $\mu=e^\eta$ | $\mu$ |

For the two count observations, premultiplication by $\operatorname{diag}(2,4)$ scales the design rows to $(2,2)$ and $(4,8)$. The resulting Hessian is shown in the figure. At an unpenalized finite optimum with a column of ones, the first score equation gives $\sum_i\hat\mu_i=\sum_i y_i$. The fitted model matches the aggregate count even though individual errors remain.

### Trace one matrix entry

![Build the Poisson Hessian. Xᵀ (2 by 2) times Weighted design (2 by 2) gives Hessian H (2 by 2). Row 2, column 2 gives 18.](../diagrams/matrix/09_generalized_linear_models.svg)

The slope curvature is 18 because the second row has both a larger expected count and a larger feature value.

## Further analysis

**How do we compare counts observed for different lengths of time?**

Two shops report 2 orders in one hour and 12 orders in three hours. Derive a shared Poisson rate and explain why averaging the two rates gives a different answer.

Let $t_i>0$ be exposure, $y_i$ the count, and $e^b$ a shared hourly rate. Then $\mu_i=t_i e^b$ and $\log\mu_i=b+\log t_i$. The last term is an offset whose coefficient is fixed at one.

$$
\ell(b)=\sum_i[y_i(b+\log t_i)-t_i e^b-\log(y_i!)],\qquad \ell'(b)=\sum_i(y_i-t_i e^b).\tag{9}
$$

Setting the score to zero gives 14 orders over 4 hours, or 3.5 per hour. The ordinary mean of 2 and 4 is 3 because it assigns the same weight to a one-hour observation and a three-hour observation. Negative curvature $-\sum_i\mu_i$ confirms the maximum.

**Implementation problem.** Solve for the shared rate by maximizing the likelihood. Check the score and compare with the unweighted average of rates.

[Companion problem set](../notebooks/09_generalized_linear_models.ipynb) · [Study note](../notes/09_generalized_linear_models.md#problems)

**Connection to [IRLS (Iteratively Reweighted Least Squares)](10_irls.md).** Why is the Poisson working weight proportional to the current fitted mean?

## Quick revision

**What to remember.** A log link ensures positive means and makes additive changes in score multiplicative on the count scale.

**Recall.** What changes when a count covers twice as long a time window?

<details>
<summary>Check your answer</summary>

For a constant rate, add $\log 2$ to the log mean as a known exposure offset. This doubles the expected count without changing the coefficients.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/09_generalized_linear_models.ipynb)

## Notebook experiment

At the same fitted mean, how does a count of zero differ from a count of eight in its effect on the fit?

<details>
<summary>How to interpret the experiment</summary>

At a fitted mean of 4 the derivatives of negative log likelihood with respect to the linear predictor are 4 and −4 for counts 0 and 8. Descent pushes the two scores in opposite directions. The exponential inverse link keeps both predicted means positive.

</details>

### From the example to a fitted model

All rows represent equal observation windows. Two measurements change the expected count multiplicatively. Observe the difference between the expected rate and the sampled count.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn log rate coefficients using only the training fold. Apply the frozen pipeline to its validation rows and compare **mean Poisson deviance** across the same folds. Use mean Poisson deviance to penalize poor relative fits. Check whether all fitted rates are positive.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb N_0$, consider log-linear Poisson means. Use Poisson negative log likelihood. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

Each gradient costs $O(nd)$ time and $O(n+d)$ auxiliary space. Large log means overflow. Scale inputs, compare residual variance with fitted means and consider negative binomial for overdispersion. Unequal observation windows require a log exposure offset or an equivalent rate model.

## Check your understanding

1. Show how the identity link and a Gaussian response recover least squares.
2. Replace the first feature by its square in the data-generating equation only. Plot validation residuals against that feature. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

For fixed Gaussian variance and $\mu=x^\top w$, the negative log likelihood is a constant plus $\sum_i(y_i-x_i^\top w)^2/(2\sigma^2)$. Positive scaling leaves the minimizer unchanged.

</details>

[Compare with IRLS (Iteratively Reweighted Least Squares)](10_irls.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
