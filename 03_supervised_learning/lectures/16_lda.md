# 03.3d · Linear Discriminant Analysis (LDA)

**Module 03** · Supervised Learning · Syllabus 3d · [Open the notebook](../notebooks/16_lda.ipynb)  
**Prerequisite** · [Naive Bayes (Gaussian, Multinomial, Bernoulli)](13_naive_bayes.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#why-a-gaussian-model-can-give-logistic-probabilities) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Compare Gaussian classes using one shared covariance. The common quadratic part cancels, leaving a linear score for each class.

**Why does one shared covariance turn bell-shaped densities into straight decision boundaries?**

![Two Gaussian densities centered at 0 and 2, both with variance 2, meet at 1. A higher prior for class 0 shifts the boundary to 2.10.](../diagrams/16_lda.svg)

*With equal priors, the density crossing is the decision boundary. With priors 0.75 and 0.25, the boundary shifts to 1 + log 3 even though both densities stay fixed.*

## A classifier built from class centers and a shared shape

Two factories make parts of slightly different lengths and widths. Longer parts tend to be wider at both factories. An observation that is large in both dimensions may be quite ordinary, while one that is long and very narrow may be unusual. Euclidean distance to the class centers ignores that relationship.

Linear discriminant analysis (LDA) models the measurements within each class by a Gaussian cloud. Each factory has a different center $\mu_c$ and prior share $\pi_c$. Both share one covariance matrix $\Sigma$, which describes the spread and orientation of the cloud.

### Estimate shape after removing the centers

Calculate the mean within each class first. For each row subtract its own class mean. With $K$ classes and $n>K$, a pooled within-class covariance estimate is

$$
\hat\Sigma=\frac{1}{n-K}\sum_i(x_i-\hat\mu_{y_i})(x_i-\hat\mu_{y_i})^\top.\tag{1}
$$

For a class of size $n_c>0$, the scatter around its sample mean equals the scatter around the true mean minus $n_c(\hat\mu_c-\mu_c)(\hat\mu_c-\mu_c)^\top$. Under independent sampling these two terms have expectations $n_c\Sigma$ and $\Sigma$ because $\operatorname{Cov}(\hat\mu_c)=\Sigma/n_c$. Summing gives $(n-K)\Sigma$, explaining the unbiased divisor for $n>K$. Within each class the centered rows sum to zero, limiting the pooled rank to $n-K$.

Subtracting the global mean instead would mix separation between factories into our estimate of variation within factories. The inverse covariance in the squared distance $(x-\mu_c)^\top\Sigma^{-1}(x-\mu_c)$ downweights directions that naturally vary a lot.

### Where is the boundary?

For equal priors and a shared spherical covariance, choose the nearest center. With common but tilted clouds the boundary has normal vector $\Sigma^{-1}(\mu_1-\mu_0)$. The prior contributes a constant to the score and shifts the boundary. In one dimension, increasing the prior of factory zero moves the boundary toward factory one.

## Matrix form

For $K$ classes stack the $d$-dimensional means as rows of $M\in\mathbb R^{K\times d}$. Let $\Sigma$ be the pooled $d\times d$ within-class covariance and $\pi$ the prior vector. Each row of $X$ receives $K$ scores.

$$
\Sigma W=M^\top,\quad b_c=\log\pi_c-\tfrac12\mu_c^\top W_{:c}\tag{2}
$$

$$
S=XW+\mathbf1_n b^\top,\qquad \hat c_i=\arg\max_c S_{ic}\tag{3}
$$

The $c$th column of $W$ is $\Sigma^{-1}\mu_c$. In the log-density expansion the term $-x^\top\Sigma^{-1}x/2$ is identical across classes. Removing that term leaves an affine score.

### Cancel the common quadratic term

Assume $X|Y=c\sim N(\mu_c,\Sigma)$ with common positive definite covariance. Take log prior plus log density. The normalizing term is common to all classes. Expand $(x-\mu_c)^\top\Sigma^{-1}(x-\mu_c)$ into $x^\top\Sigma^{-1}x-2x^\top\Sigma^{-1}\mu_c+\mu_c^\top\Sigma^{-1}\mu_c$. Drop the common quadratic term and multiply the rest by $-1/2$.

This gives the affine discriminant below. Fit means by class and pool within-class residual outer products across all training rows.

$$
\delta_c(x)=x^\top\Sigma^{-1}\mu_c-\tfrac12\mu_c^\top\Sigma^{-1}\mu_c+\log\pi_c\tag{4}
$$

## Worked matrix example

$$
X=\begin{bmatrix}0.5\\1.5\end{bmatrix},\quad M=\begin{bmatrix}0\\2\end{bmatrix},\quad \Sigma=[2],\quad W=\begin{bmatrix}0&1\end{bmatrix}\tag{5}
$$

$$
S=\begin{bmatrix}0&0.5\\0&1.5\end{bmatrix}+\begin{bmatrix}0&-1\\0&-1\end{bmatrix}=\begin{bmatrix}0&-0.5\\0&0.5\end{bmatrix}\tag{6}
$$

Equal priors allow us to omit their common log value. The first row goes to class 0 and the second to class 1. The columns tie at $x=1$.

<details>
<summary>Check the arithmetic with scalar equations</summary>

In one dimension let means be $0,2$, variance 2 and priors equal. Dropping the common log prior, scores are $0$ and $x-1$. At 1.5 the difference is 0.5, favoring the second class. They tie at 1.

</details>

## Why a Gaussian model can give logistic probabilities

For two classes with the same positive definite covariance, Bayes' rule gives the posterior log odds as the difference between their two discriminants.

$$
\begin{aligned}
\log\frac{P(1\mid x)}{P(0\mid x)}
&=x^\top\Sigma^{-1}(\mu_1-\mu_0)+b,\\
b&=\log\frac{\pi_1}{\pi_0}
-\tfrac12(\mu_1+\mu_0)^\top\Sigma^{-1}(\mu_1-\mu_0).
\end{aligned}\tag{7}
$$

Set $w=\Sigma^{-1}(\mu_1-\mu_0)$. Exponentiating the log odds and using $P(0\mid x)=1-P(1\mid x)$ yields $P(1\mid x)=\sigma(w^\top x+b)$. For the example $w=1$ and $b=-1$. At $x=1.5$, the posterior probability of class one is $\sigma(0.5)\approx0.622$.

LDA estimates priors, means and a shared covariance from the joint data. Logistic regression estimates the conditional score coefficients directly. They can describe the same boundary while producing different fitted coefficients from a finite sample.

**Geometry.** If $\Sigma=LL^\top$, transform $x$ and each $\mu_c$ by solving against $L$. The Mahalanobis distance becomes $\|L^{-1}x-L^{-1}\mu_c\|^2$. With equal priors, classifying by the nearest transformed center gives exactly the LDA decision.

### Trace one matrix entry

![Turn two measurements into class scores. Measurements X (2 by 1) times Class weights W (1 by 2) gives Before biases (2 by 2). Row 2, column 2 gives 3/2.](../diagrams/matrix/16_lda.svg)

Add the second class bias of −1 after this multiplication. The second row then favors class one by 0.5.

## Further analysis

**When is a linear discriminant just a nearest-center rule?**

Derive the nearest-center interpretation under equal priors and shared positive definite covariance. Give a point whose class changes under ordinary Euclidean distance.

Let $\Sigma=LL^\top$ be the common covariance with invertible triangular factor $L$. Set $z=L^{-1}x$ and $c_k=L^{-1}\mu_k$ for class mean $\mu_k$. Equal priors remove the remaining class offsets.

$$
(x-\mu_k)^\top\Sigma^{-1}(x-\mu_k)=\|z-c_k\|^2.\tag{8}
$$

With covariance $\operatorname{diag}(9,1)$ and means $(0,0),(3,2)$, the point $(3,0)$ is two units from the second center and three from the first. After whitening these distances become two and one. The noisier first coordinate has less influence.

**Implementation problem.** Whiten with a Cholesky factor and compare the resulting distances with Gaussian discriminant scores.

[Companion problem set](../notebooks/16_lda.ipynb) · [Study note](../notes/16_lda.md#problems)

**Connection to [Logistic Regression](05_logistic_regression.md).** Expand the whitened distances. Which coefficients form the log odds of the two classes?

## Quick revision

**What to remember.** A shared covariance makes the quadratic terms cancel when comparing classes.

**Recall.** Why use within-class covariance rather than the covariance of all raw rows?

<details>
<summary>Check your answer</summary>

Pooling residuals around each class center estimates the spread inside a class. Global covariance also includes the separation between centers.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/16_lda.ipynb)

## Notebook experiment

Keep both distributions fixed. How far does the decision boundary move when the first class becomes three times as common?

<details>
<summary>How to interpret the experiment</summary>

The zero crossing shifts by $\log 3$. The lines stay parallel because changing a prior alters the intercept, while the slope comes from the means and common variance.

</details>

### From the example to a fitted model

Three classes have different centers but the same tilted Gaussian spread. Overlap makes some errors unavoidable.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{9}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn priors, class means and pooled covariance using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Shrinkage pulls the pooled covariance toward a scaled identity. Inspect how class boundaries turn as correlations receive less weight.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1,2\}$, consider linear Gaussian discriminants. Use negative log probability of the observed class, $-\log p_y(x)$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{10}
$$

</details>

## Cost and failure modes

Pooling and factoring costs $O(nd^2+d^3)$ time and $O(d^2+Kd)$ space for $K$ classes. When $d>n-K$ the pooled estimate is singular. Use shrinkage or an SVD. Very different class spreads suggest QDA.

## Check your understanding

1. Shift the first prior to 0.75 and solve for the new boundary.
2. Make the two feature columns almost identical and compare shrinkage settings. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

The second score minus the first is $x-1+\log(.25/.75)$. A tie occurs at $x=1+\log 3$. The less likely class needs more evidence.

</details>

[Compare with Quadratic Discriminant Analysis (QDA)](17_qda.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
