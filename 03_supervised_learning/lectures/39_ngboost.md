# 03.6l · NGBoost (Natural Gradient Boosting)

**Module 03** · Supervised Learning · Syllabus 6l · [Open the notebook](../notebooks/39_ngboost.ipynb)  
**Prerequisite** · [Gradient Boosting Machines (GBM)](33_gradient_boosting.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#why-rescale-the-gradient-by-fisher-information) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

NGBoost predicts a conditional distribution. In a Gaussian example it learns both a mean and a log standard deviation. A natural gradient rescales their updates using the distribution's local geometry.

**How can a model predict both a typical value and changing uncertainty?**

![Two normal forecasts share a mean of 30 minutes. The standard deviations are 1 and 4, giving a narrow and a wide distribution respectively.](../diagrams/39_ngboost.svg)

*For these illustrative normal forecasts, the central 90% intervals are about 28.4–31.6 and 23.4–36.6 minutes. The second route needs a larger time buffer.*

## Predict how uncertain each individual forecast is

Two routes have the same average travel time of 30 minutes. The first usually takes 29 to 31 minutes. The second ranges widely with traffic. A model trained to report only the mean can give identical answers on both routes. A dispatcher choosing a buffer needs the spread too.

For this lesson let $Y\mid x\sim\mathcal N(\mu(x),\sigma(x)^2)$. NGBoost builds an additive predictor for each distribution parameter. Predicting $s=\log\sigma$ makes the implied scale $\sigma=e^s$ positive.

### Why a model cannot win by widening every interval

Write $r=y-\mu$. Ignoring a shared constant, the negative log density is

$$
L=\log\sigma+\frac{r^2}{2\sigma^2}.\tag{1}
$$

For a residual of 2, scales 1, 2 and 4 give losses $2$, $\log 2+0.5\approx1.193$ and $\log 4+0.125\approx1.511$. A very narrow forecast pays for being surprised. A very wide forecast spreads probability over too many outcomes. The target is low average loss on fresh observations.

### Why use a natural gradient?

A one-unit change in minutes and a one-unit change in log standard deviation affect the distribution differently. The Fisher information matrix $I$ measures local sensitivity of a probability model to parameter changes. Multiplying the ordinary gradient by $I^{-1}$ accounts for these different scales. With the Gaussian parameterization below a residual of one standard deviation leaves the scale target unchanged. A larger magnitude pushes the scale up. Fit separate weak learners to the location and scale directions and take a controlled step.

## Matrix form

For $n$ rows let $\Theta=[\mu,s]\in\mathbb R^{n\times2}$, $\sigma_i=e^{s_i}$ and $z_i=(y_i-\mu_i)/\sigma_i$. Each row has a two-vector loss gradient $g_i$ and a $2\times2$ Fisher information matrix $I_i$ for the negative log density.

$$
g_i=\begin{bmatrix}-z_i/\sigma_i\\1-z_i^2\end{bmatrix},\quad I_i=\begin{bmatrix}\sigma_i^{-2}&0\\0&2\end{bmatrix}\tag{2}
$$

$$
d_i=-I_i^{-1}g_i=\begin{bmatrix}y_i-\mu_i\\(z_i^2-1)/2\end{bmatrix}\tag{3}
$$

For a Gaussian observation the loss up to a constant is $s_i+z_i^2/2$. The Fisher solve rescales the mean gradient by $\sigma_i^2$ and halves the log-scale gradient.

### Derive both natural gradient components

For a normal predictive distribution use negative log density $\ell=s+(y-\mu)^2e^{-2s}/2+\text{constant}$. Differentiate in $(\mu,s)$ to get $((\mu-y)/\sigma^2,1-(y-\mu)^2/\sigma^2)$.

For standard normal $Z=(Y-\mu)/\sigma$, the second and fourth moments are 1 and 3 and odd moments vanish. The expected gradient outer product therefore has diagonal $(1/\sigma^2,1-2+3)$ and zero cross term. Multiplying by its negative inverse gives the natural descent direction. Fit a learner per coordinate and scale the step. Large standardized errors push predicted spread up.

## Worked matrix example

$$
y=\begin{bmatrix}5\\1\end{bmatrix},\quad\mu=\begin{bmatrix}1\\1\end{bmatrix},\quad \sigma=\begin{bmatrix}2\\2\end{bmatrix},\quad z=\begin{bmatrix}2\\0\end{bmatrix}\tag{4}
$$

$$
D=\begin{bmatrix}d_1^\top\\d_2^\top\end{bmatrix}=\begin{bmatrix}4&1.5\\0&-0.5\end{bmatrix}\tag{5}
$$

Fit a weak learner to each column of $D$. An exact step of size 0.1 would give means $(1.4,1)^\top$ and scales $(2e^{0.15},2e^{-0.05})^\top$. The second row already has the correct mean, but its scale target is negative.

### Translate a log-scale step back to original units

The scale update is multiplicative. For a step size of 0.1 the first scale grows by a factor of $e^{0.15}\approx1.162$, while the second shrinks by $e^{-0.05}\approx0.951$. Updating the log scale keeps both standard deviations positive.

## Why rescale the gradient by Fisher information?

An ordinary step minimizes a linear approximation to loss with a penalty on Euclidean displacement. For a distribution, a unit change in log scale has a different effect from a unit change in location. For small displacements $u$, the local change in a regular parametric distribution, measured by KL divergence, is approximately $u^\top I(\theta)u/2$.

For the Gaussian case, take the expected log density ratio under the original distribution. The original squared deviation has expectation $\sigma^2$. After shifting the mean, $E[(Y-\mu-a)^2]=\sigma^2+a^2$, while the log ratio of scales is $b$. The exact divergence from $(\mu,\sigma)$ to $(\mu+a,\sigma e^b)$ is

$$
b+\tfrac12 e^{-2b}(1+a^2/\sigma^2)-\tfrac12.\tag{6}
$$

Insert $e^{-2b}=1-2b+2b^2+O(b^3)$ and keep terms up to second order. The constant and linear terms cancel, leaving $a^2/(2\sigma^2)+b^2$. This recovers the diagonal metric $I=\operatorname{diag}(\sigma^{-2},2)$ in $(\mu,\log\sigma)$ coordinates.

Now minimize $g^\top u+u^\top I u/(2\eta)$ for a positive step parameter $\eta$. Differentiating gives $g+Iu/\eta=0$, so $u=-\eta I^{-1}g$. This is the natural gradient update. For the two rows above the scales match, so the same inverse Fisher matrix can transform both rows. With unequal scales each row requires its own metric. The fitted weak learners approximate these directions before the stage step is chosen.

### Trace one matrix entry

![Rescale both rows of the negative gradient. Negative gradients (2 by 2) times Inverse Fisher (2 by 2) gives Natural targets (2 by 2). Row 1, column 2 gives 3/2.](../diagrams/matrix/39_ngboost.svg)

The first location correction becomes 4 while the log-scale correction becomes 1.5. Both are targets before shrinkage.

## Further analysis

**Do wider intervals always make a probabilistic forecast better?**

For a fixed Gaussian predictive mean and several held-out responses, find the single standard deviation minimizing mean negative log likelihood. State the exceptional case.

Let $r_i$ be the residuals and $M=n^{-1}\sum_i r_i^2$. For positive common scale $s$, average negative log likelihood up to a constant is

$$
L(s)=\log s+\frac{M}{2s^2},\qquad L'(s)=\frac{s^2-M}{s^3}.\tag{7}
$$

For $M>0$ the derivative changes sign at $\sqrt M$. The log term charges for spreading mass too widely. If $M=0$, likelihood favors collapse toward zero scale. This diagnostic uses a fixed mean and common scale. Evaluate a tuned forecast on fresh data.

**Implementation problem.** Compare candidate scales for residuals 1 and minus 3. Locate the best scale analytically and verify it on a dense grid.

[Companion problem set](../notebooks/39_ngboost.ipynb) · [Study note](../notes/39_ngboost.md#problems)

**Connection to [Bayesian Linear Regression](08_bayesian_linear_regression.md).** Which part of a Bayesian predictive variance accounts for uncertainty in the fitted mean?

## Quick revision

**What to remember.** A probabilistic predictor must place mass near observed outcomes while avoiding needlessly wide intervals.

**Recall.** When does the log-scale target switch from shrinking to expanding the interval?

<details>
<summary>Check your answer</summary>

At $|z_i|=1$. Larger absolute standardized residuals give positive scale targets. Evaluate the resulting intervals on new observations because the fitted learners approximate these rowwise targets.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/39_ngboost.ipynb)

## Notebook experiment

How much does the preferred scale depend on the residual size?

<details>
<summary>How to interpret the experiment</summary>

For one nonzero residual the curve is minimized at its absolute size. A useful model must estimate the conditional distribution before seeing the next response. Check coverage in separate regions because a good overall average can hide a badly underestimated spread.

</details>

### From the example to a fitted model

The response oscillates while the noise standard deviation rises from 0.15 to 1.05. A useful interval should be wider on the right.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{8}
$$

On each training fold, pass the selected columns through unchanged. Fit the location and scale models on that fold. Apply the frozen pipeline to its validation rows and compare **mean negative log density** across the same folds. Select on held-out negative log density. Check whether prediction intervals expand where the generated noise increases.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider Gaussian predictive distributions with boosted parameters. Use negative log density of the observed response. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{9}
$$

</details>

## Cost and failure modes

With two parameters and $B$ rounds expect $2B$ base fits plus line search and $O(n)$ working values. Bound very small scales in custom implementations. Compare log scores, interval coverage and widths across noise regions. A Gaussian can understate asymmetric tails.

## Check your understanding

1. Find the natural scale direction at zero residual. Why could interpolation encourage extreme confidence?
2. Compare 90% interval coverage separately for negative and positive inputs. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

At zero residual the log-scale direction is $-1/2$. Repeated exact mean fits can keep reducing predicted spread on the training set. Check interval coverage on unseen rows.

</details>

[Compare with Gaussian Processes](15_gaussian_processes.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

Further reading · [Duan et al., NGBoost](https://proceedings.mlr.press/v119/duan20a.html)
