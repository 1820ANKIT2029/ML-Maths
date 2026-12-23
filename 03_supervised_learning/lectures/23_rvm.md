# 03.4e · Relevance Vector Machines (RVM)

**Module 03** · Supervised Learning · Syllabus 4e · [Open the notebook](../notebooks/23_rvm.ipynb)  
**Prerequisite** · [Bayesian Linear Regression](08_bayesian_linear_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#integrate-out-the-weights-before-selecting-centers) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

A relevance vector machine starts with candidate basis functions and learns how strongly to shrink each weight. Its regression version keeps a Gaussian posterior over the active weights.

**Can the data decide which training points deserve their own basis function?**

![Five candidate Gaussian basis functions are shown on the left. Two strongly suppressed weights are removed, leaving three active basis functions.](../diagrams/23_rvm.svg)

*This schematic shows pruning after precision updates. The horizontal position of each peak marks where a training example supplies a basis function.*

## Start with one center per training example

Start with a smooth bump at every measured input. Many bumps overlap. A relevance vector machine (RVM) learns a separate preference for keeping each weight small. Centers whose weights are effectively suppressed can be dropped. The remaining training inputs are called relevance vectors.

Let $\Phi_{ij}=k(x_i,x_j)$ be the response of bump $j$ at row $i$. Use $y=\Phi w+\epsilon$ with Gaussian noise precision $\beta$. Each weight has a zero-mean normal prior with its own precision $\alpha_j$.

$$
w_j\sim\mathcal N(0,\alpha_j^{-1}),\qquad
p(y\mid\alpha,\beta)=\int p(y\mid w,\beta)p(w\mid\alpha)\,dw.\tag{1}
$$

The integral is the **evidence**. It averages how well the weights explain the observations under the current prior. Adjusting the precisions to increase this quantity is called empirical Bayes.

### Follow one round of fitting

1. Assemble the diagonal matrix $A$ of prior precisions. Use the current values to find the posterior mean $\mu$ and covariance $S$ of the weights.
2. Compare each posterior variance $S_{jj}$ with its prior variance $1/\alpha_j$. The quantity $\gamma_j=1-\alpha_jS_{jj}$ measures how much uncertainty that observation set removed relative to the prior.
3. Update the precision using $\gamma_j/\mu_j^2$ when the denominator is nonzero. A very large precision concentrates the next prior near zero. Drop strongly suppressed columns and repeat.

The regression lab fixes the noise variance, limits iterations and uses a numerical cutoff. A relevance vector survives a Bayesian precision update. An SVM support vector arises from a margin constraint. Their selected sets can differ on the same measurements.

## Matrix form

Let $\Phi\in\mathbb R^{n\times m}$ have one column per active center. The weight prior has diagonal precision $A=\operatorname{diag}(\alpha_1,\ldots,\alpha_m)$. Noise precision is $\beta$. Write $S$ for the $m\times m$ posterior covariance and $\mu$ for the mean.

$$
S^{-1}=A+\beta\Phi^\top\Phi,\qquad \mu=\beta S\Phi^\top y\tag{2}
$$

$$
\gamma_j=1-\alpha_jS_{jj},\quad \alpha_j^{\rm new}=\gamma_j/\mu_j^2,\qquad \hat y_*=\Phi_*\mu\tag{3}
$$

Each $S_{jj}$ is a posterior variance. The factor $\gamma_j$ compares it with prior variance $1/\alpha_j$. The update estimates a separate shrinkage strength for each basis.

### Derive the precision update from the evidence

Use Gaussian noise precision $\beta$ and independent zero-mean Gaussian weights with precisions $A=\operatorname{diag}(\alpha)$. Completing the square gives the posterior mean and covariance in the matrix form. Differentiate log marginal likelihood by moving the derivative inside the Gaussian integral. Dividing by the evidence turns the derivative into the posterior expectation of $\partial\log p(w_j|\alpha_j)/\partial\alpha_j$. This equals $1/(2\alpha_j)-(\mu_j^2+S_{jj})/2$. At a stationary point $\alpha_j\mu_j^2=1-\alpha_jS_{jj}$. Reusing the old posterior on the right yields the fixed-point update. Large precision suppresses a basis, leaving relevance vectors.

The lab implements a simplified regression RVM with fixed noise.

## Worked matrix example

$$
\Phi=I_2,\quad A=I_2,\quad \beta=1,\quad y=\begin{bmatrix}2\\0.2\end{bmatrix}\tag{4}
$$

$$
S=\tfrac12 I_2,\quad \mu=\begin{bmatrix}1\\0.1\end{bmatrix},\quad \alpha^{\rm new}=\begin{bmatrix}0.5/1^2\\0.5/0.1^2\end{bmatrix}=\begin{bmatrix}0.5\\50\end{bmatrix}\tag{5}
$$

Both bases have $\gamma_j=0.5$. The smaller posterior mean produces a much larger next precision. On the next fit that weight is pulled harder toward zero. This example shows a single fixed-point update.

### What if the design columns overlap?

If the two columns were identical, the data would constrain only the sum of their coefficients. The likelihood would be unchanged after adding a value to one weight and subtracting it from the other. Separate prior precisions then matter even more. Treat the surviving centers as a description of this particular fit.

## Integrate out the weights before selecting centers

For $w\sim\mathcal N(0,A^{-1})$ and $y=\Phi w+\epsilon$ with independent $\epsilon\sim\mathcal N(0,\beta^{-1}I_n)$, the response is Gaussian. Its covariance is

$$
C=\beta^{-1}I_n+\Phi A^{-1}\Phi^\top
=\beta^{-1}I_n+\sum_{j=1}^m\alpha_j^{-1}\phi_j\phi_j^\top,\tag{6}
$$

where $\phi_j$ is column $j$ of $\Phi$. Increasing a precision suppresses one rank-one contribution. The log evidence is

$$
\log p(y\mid\alpha,\beta)
=-\tfrac12\left(n\log(2\pi)+\log\det C+y^\top C^{-1}y\right).\tag{7}
$$

The last term measures mismatch in covariance-scaled units. The determinant term penalizes spreading probability mass across a large volume. This balance appears only after integrating over the uncertain weights.

For $\Phi=I_2$ in the numerical example, the posterior mean is the signal times $1/(1+\alpha_j)$ when $\beta=1$. After the first update the means become $2/1.5=4/3$ and $0.2/51\approx0.00392$. The second basis is effectively suppressed. This is one iteration. The fixed-point equations characterize stationary behavior and need not select the same centers from every initialization.

### Trace one matrix entry

![Apply the posterior covariance to the data. Posterior S (2 by 2) times Response y (2 by 1) gives Mean μ (2 by 1). Row 2, column 1 gives 0.1.](../diagrams/matrix/23_rvm.svg)

Both posterior variances equal 1/2. The much smaller second mean drives its next precision up to 50.

## Further analysis

**What happens to a basis function as its prior precision grows?**

Take one basis column with unit observation noise variance. Derive its posterior mean, variance and effective contribution as the prior precision tends to infinity.

Let $v$ denote the basis column, $y$ the response, and $w$ its weight with Gaussian prior precision $\alpha$. Completing the square in $\|y-vw\|^2+\alpha w^2$ gives

$$
S=(\alpha+v^\top v)^{-1},\qquad m=S v^\top y,\qquad \gamma=1-\alpha S=\frac{v^\top v}{\alpha+v^\top v}.\tag{8}
$$

Here $S$ is posterior variance, $m$ is posterior mean and $\gamma$ measures the effective degree of freedom. All three approach zero. Removing this basis then changes the predicted mean by very little for bounded query features.

**Implementation problem.** For a two-entry basis column, compare the posterior statistics at three precision values and verify the shrinkage limit numerically.

[Companion problem set](../notebooks/23_rvm.ipynb) · [Study note](../notes/23_rvm.md#problems)

**Connection to [Ridge Regression (L2)](02_ridge_regression.md).** Compare the effect of a separate precision for every weight with a common ridge penalty.

## Quick revision

**What to remember.** Separate weight precisions let a Bayesian model suppress individual basis functions.

**Recall.** What should an implementation do if a posterior mean approaches zero?

<details>
<summary>Check your answer</summary>

The ratio becomes numerically unstable. Guard the denominator and check the updated precision before pruning a column. A small posterior mean alone does not justify deleting the basis.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/23_rvm.ipynb)

## Notebook experiment

Keep the basis and noise fixed. Which target magnitudes lead to the largest next precision?

<details>
<summary>How to interpret the experiment</summary>

Here the mean is half the target and the posterior variance stays at one half. The next precision is $2/y^2$. Doubling the target divides that precision by four. This is a single update, before any centers are pruned.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{9}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn retained centers and posterior weights using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Each training input starts as a candidate center. Examine how many remain after precision updates.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider sparse Bayesian basis expansions. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{10}
$$

</details>

## Cost and failure modes

For $m$ active centers each iteration takes $O(nm^2+m^3)$ time and $O(nm+m^2)$ space. Clip denominators and prune cautiously. Evidence optimization can settle at different local optima. Check active counts against validation error and compare kernel ridge.

## Check your understanding

1. Derive the observation variance from the posterior and explain why fixed noise may misstate uncertainty.
2. Change the pruning threshold by a factor of ten. Track retained centers and validation error. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

For test feature vector $\phi_*$, the variance of $\phi_*^\top w$ is $\phi_*^\top S\phi_*$. Independent observation noise adds $\beta^{-1}$. Fixing that term cannot represent input-dependent changes in noise.

</details>

[Compare with Radial Basis Function Networks (RBF)](42_rbf_network.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

Further reading · [Tipping, Sparse Bayesian Learning and the Relevance Vector Machine](https://www.jmlr.org/papers/v1/tipping01a.html)
