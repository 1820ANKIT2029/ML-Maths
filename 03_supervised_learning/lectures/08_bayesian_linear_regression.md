# 03.1h · Bayesian Linear Regression

**Module 03** · Supervised Learning · Syllabus 1h · [Open the notebook](../notebooks/08_bayesian_linear_regression.ipynb)  
**Prerequisite** · [Ridge Regression (L2)](02_ridge_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#two-future-predictions-need-not-be-independent) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Place a Gaussian prior on regression weights and update it using the data. The posterior describes plausible lines, and a predictive distribution also accounts for observation noise.

**How uncertain is the line, and how much more variable is a new observation?**

![Two intervals surround the posterior mean line. At the origin the mean is fixed but the next observation still has a nonzero interval.](../diagrams/08_bayesian_linear_regression.svg)

*The middle line has slope 5/3. Only the outer band includes the unit noise variance of a new observation.*

## A distribution over plausible lines

Suppose you have just two measurements of a new machine's output. Least squares returns a single slope. A Bayesian analysis also asks how plausible nearby slopes remain after seeing those measurements.

Start with a probability distribution over the slope, called a **prior**. A zero-centered normal prior assigns more probability to moderate slopes. The **likelihood** measures how well each candidate slope explains the observed responses under a noise model. Their product, normalized to integrate to one, gives the **posterior**.

### Work with precision in one dimension

Precision is inverse variance. A large prior precision $\alpha$ concentrates the slope near zero. A large noise precision $\beta$ means observations are reliable. For $y_i=wx_i+\epsilon_i$ with independent noise variance $1/\beta$, the terms depending on $w$ in twice the negative log density are

$$
\alpha w^2+\beta\sum_i(y_i-wx_i)^2
=(\alpha+\beta\sum_i x_i^2)w^2-2\beta w\sum_i x_iy_i+\text{constant}.\tag{1}
$$

Match this to $(w-m)^2/S$. Comparing coefficients gives

$$
S=\frac{1}{\alpha+\beta\sum_i x_i^2},\qquad
m=\frac{\sum_i x_i y_i}{\sum_i x_i^2+\alpha/\beta}.\tag{2}
$$

The mean equals the ridge solution with penalty $\alpha/\beta$. The variance $S$ quantifies what remains uncertain. A point at zero carries no information about a slope through the origin. A measurement farther from zero adds more precision if the noise variance stays constant.

### Which interval do you need?

The uncertainty in the mean response at $x_*$ is $x_*^2S$. A future measurement varies around that mean too, adding $1/\beta$. Reporting the first interval for the second task understates uncertainty. The full lab estimates precisions and includes an intercept, whereas the hand calculation fixes both precisions and uses no intercept.

## Matrix form

Let $X$ be $n\times d$, $w\sim\mathcal N(0,\alpha^{-1}I_d)$ and $y\mid w\sim\mathcal N(Xw,\beta^{-1}I_n)$. Write $m$ and $S$ for the posterior mean and covariance of $w$. The $q$ new rows form $X_*$.

$$
S^{-1}=\alpha I_d+\beta X^\top X,\qquad m=\beta S X^\top y\tag{3}
$$

$$
E[y_*\mid y]=X_*m,\quad \operatorname{Cov}(y_*\mid y)=X_*S X_*^\top+\beta^{-1}I_q\tag{4}
$$

The weight posterior has precision equal to prior precision plus data precision. Multiplying by $X_*$ propagates weight uncertainty to new predictions. Only fresh measurement noise contributes the extra diagonal term.

### Complete the square in several dimensions

Use a zero-mean Gaussian weight prior with precision $\alpha>0$ and independent Gaussian noise with precision $\beta>0$. Twice the negative log posterior up to constants is $\alpha w^\top w+\beta(y-Xw)^\top(y-Xw)$.

Collect terms as $w^\top S^{-1}w-2w^\top\beta X^\top y$.

Set $S^{-1}m=\beta X^\top y$ and add and subtract $m^\top S^{-1}m$ to obtain $(w-m)^\top S^{-1}(w-m)$ plus a constant.

Thus $w\mid y\sim N(m,S)$.

A fresh response adds independent noise to the random linear prediction, so the variances add.

$$
S=(\alpha I+\beta X^\top X)^{-1},\quad m=\beta SX^\top y,\quad v_*=\beta^{-1}+x_*^\top Sx_*\tag{5}
$$

## Worked matrix example

$$
X=\begin{bmatrix}1\\2\end{bmatrix},\quad y=\begin{bmatrix}2\\4\end{bmatrix},\quad \alpha=\beta=1\quad\Rightarrow\quad S=1/6,\ m=5/3\tag{6}
$$

$$
X_*=\begin{bmatrix}0\\3\end{bmatrix},\quad X_*m=\begin{bmatrix}0\\5\end{bmatrix},\quad \operatorname{Cov}(y_*\mid y)=\begin{bmatrix}1&0\\0&2.5\end{bmatrix}\tag{7}
$$

The line goes through zero. At input 3 the uncertain slope contributes $9/6=1.5$ variance and new noise contributes 1. At zero only the observation noise remains.

<details>
<summary>Check the arithmetic with scalar equations</summary>

With one weight, $X=(1,2)^\top$, $y=(2,4)$ and both precisions 1, posterior precision is $1+5=6$ and mean $10/6=5/3$. At $x_*=3$ the mean is 5, latent variance $9/6=1.5$ and observation variance $2.5$. The lab also estimates precisions from data using Bayesian ridge.

</details>

## Two future predictions need not be independent

Write $w=m+\delta$ with $\delta\mid y\sim\mathcal N(0,S)$. Conditional on the training data, a batch of future responses is

$$
y_*=X_*m+X_*\delta+\epsilon_*,\qquad \epsilon_*\sim\mathcal N(0,\beta^{-1}I_q).\tag{8}
$$

Subtract the conditional mean and multiply by the transpose. The cross terms vanish because $\delta$ and fresh noise are independent and zero mean. The covariance is therefore $X_*S X_*^\top+\beta^{-1}I_q$.

The earlier query at zero gives a zero cross-covariance. Now try inputs 1 and 3 with the same posterior $S=1/6$. Multiplying the column of inputs by its transpose gives

$$
\operatorname{Cov}(y_*\mid y)
=\frac16\begin{bmatrix}1&3\\3&9\end{bmatrix}+I_2
=\begin{bmatrix}7/6&1/2\\1/2&5/2\end{bmatrix}.\tag{9}
$$

If the true slope exceeds our estimate, both predictions tend to undershoot. For the difference of the two future responses, take $a=(-1,1)^\top$. Then $\operatorname{Var}(a^\top y_*\mid y)=a^\top\operatorname{Cov}(y_*\mid y)a=8/3$. Treating them as independent would give $11/3$ and overstate uncertainty about the difference.

### Trace one matrix entry

![Shared slope uncertainty creates covariance. New inputs (2 by 1) times Inputs transposed (1 by 2) gives Outer product (2 by 2). Row 1, column 2 gives 3.](../diagrams/matrix/08_bayesian_linear_regression.svg)

Scale the highlighted 3 by the slope variance 1/6. Independent measurement noise changes only the diagonal.

## Further analysis

**What does a second reading teach us about uncertainty?**

Update a scalar Gaussian prior with two independent readings of equal known variance. Prove that their order does not matter.

Let the current coefficient be Gaussian with mean $m$ and variance $v$. Observing $y=w+\epsilon$ with independent Gaussian noise variance $s^2$ adds $(y-w)^2/(2s^2)$ to the negative log density. Matching the quadratic and linear terms in $w$ gives

$$
(v')^{-1}=v^{-1}+s^{-2},\qquad m'/v'=m/v+y/s^2.\tag{10}
$$

The two sufficient quantities add, so order is irrelevant. Starting at $m=0,v=1$ gives final precision $1+1/2+1/2=2$ and mean $(2/2+4/2)/2=1.5$. A future noisy reading still has variance $0.5+2$.

**Implementation problem.** Start from a standard normal prior. Process readings 2 and 4 with variance 2 in both orders and compare with the joint posterior.

[Companion problem set](../notebooks/08_bayesian_linear_regression.ipynb) · [Study note](../notes/08_bayesian_linear_regression.md#problems)

**Connection to [Gaussian Processes](15_gaussian_processes.md).** Replace the common latent scalar by a function value. Which covariance matrix represents repeated measurements?

## Quick revision

**What to remember.** Prediction uncertainty includes both uncertainty about the coefficients and noise in the next response.

**Recall.** How does this relate to ridge?

<details>
<summary>Check your answer</summary>

Dividing the posterior precision equation for the mean by $\beta$ yields $(X^\top X+(\alpha/\beta)I)m=X^\top y$. Ridge has the same point solution under matching intercept conventions.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/08_bayesian_linear_regression.ipynb)

## Notebook experiment

At what input do the plausible lines agree? Compare uncertainty about the mean with uncertainty about a new measurement.

<details>
<summary>How to interpret the experiment</summary>

The inner interval collapses at zero because this example fixes the intercept. The outer interval still includes noise there. Both widen away from zero because the same slope uncertainty is multiplied by a larger input magnitude.

</details>

### From the example to a fitted model

Each row represents a journey. Travel time includes a fixed delay and a term proportional to distance. The noise has standard deviation one minute.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{11}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn noise precision, weight precision and posterior moments using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. This changes a hyperprior on weight precision. Compare the estimated noise and weight precisions with the fixed values above.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider Gaussian posteriors over linear predictors. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{12}
$$

</details>

## Cost and failure modes

Dense fitting takes $O(nd^2+d^3)$ time and $O(d^2)$ extra memory. Solve via a factorization. A fitted intercept may be treated as fixed. Poor interval coverage can reflect changing noise or an incorrect mean curve.

## Check your understanding

1. Find the limiting predictive variance at zero input in the through-origin example.
2. Double the generated noise and compare fitted noise precision. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

The latent variance at zero is exactly zero since the line is forced through the origin. A future observation still has variance $\beta^{-1}=1$, even with unlimited training data at fixed noise precision.

</details>

[Compare with Gaussian Processes](15_gaussian_processes.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
