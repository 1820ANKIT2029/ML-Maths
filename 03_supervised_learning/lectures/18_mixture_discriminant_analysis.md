# 03.3f · Mixture Discriminant Analysis

**Module 03** · Supervised Learning · Syllabus 3f · [Open the notebook](../notebooks/18_mixture_discriminant_analysis.ipynb)  
**Prerequisite** · [Quadratic Discriminant Analysis (QDA)](17_qda.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#from-fractional-assignments-to-a-matrix-m-step) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Use several Gaussian components inside a class when one center hides distinct groups. The class labels are observed during training, while component assignments are latent.

**What if one label contains two distinct populations separated by the other class?**

![An equal mixture of two normal densities centered at −2 and 2 competes with a single class centered at zero. The two outer regions favor the mixture.](../diagrams/18_mixture_discriminant_analysis.svg)

*At zero, class B is more likely. At either outer peak, class A wins. Its average input is zero even though its density there is low.*

## When one label has more than one center

A store labels purchases as gifts or personal items. Gifts cluster around two price points, 10 and 90, while personal items cluster around 50. The mean gift price could also be 50. A Gaussian centered on that average would put the most density exactly where gifts are scarce.

Model each class as a weighted sum of simpler densities. For class $c$, first choose an unobserved component $j$ with probability $a_{cj}$. Then draw a measurement from its Gaussian. The weights are nonnegative and sum to one within each class.

### Two probabilities with different jobs

The **class posterior** asks whether this purchase is a gift. Compare class priors multiplied by their total mixture densities. The **responsibility** asks which gift component explains a purchase already labeled as a gift. It normalizes within that class only.

$$
P(j\mid x,c)=\frac{a_{cj}\,\mathcal N(x;\mu_{cj},\Sigma_{cj})}{p(x\mid c)}.\tag{1}
$$

For component contributions 0.06 and 0.02 the total class density is 0.08. The responsibilities are 0.75 and 0.25. In fitting, this row contributes three quarters of an observation to one component and one quarter to the other. These fractional counts motivate the expectation-maximization (EM) updates below. The training labels are known. Only the component assignments are missing.

## Matrix form

For $n$ queries and $m_c$ components in class $c$, let $F_c\in\mathbb R^{n\times m_c}$ contain component densities and $a_c$ their mixing weights. The vector $u_c$ holds class-conditional densities. $R_c$ gives within-class component probabilities where $u_c>0$.

$$
u_c=F_ca_c,\quad R_c=\operatorname{diag}(u_c)^{-1}F_c\operatorname{diag}(a_c)\tag{2}
$$

$$
S=[\pi_1u_1,\ldots,\pi_Ku_K],\qquad P=\operatorname{diag}(S\mathbf1_K)^{-1}S\tag{3}
$$

There are two normalizations. Divide each component's contribution by the total density within a class to get a responsibility. Divide each prior-weighted class density by their sum to get a label probability.

### Fit the components by expectation maximization

Keep the observed class fixed and introduce a latent component. Bayes within class gives responsibilities $r_{ij}=a_jN_j(x_i)/\sum_l a_lN_l(x_i)$.

In the expected complete log likelihood, maximize $\sum_j N_j^*\log a_j$ subject to weights summing to one.

Setting $N_j^*/a_j=\lambda$ and summing gives $\lambda=n_c$, so $a_j=N_j^*/n_c$ where $N_j^*=\sum_i r_{ij}$.

Setting $\sum_i r_{ij}\Sigma_j^{-1}(x_i-\mu_j)=0$ gives $\mu_j=\sum_i r_{ij}x_i/N_j^*$. For $N_j^*>0$ set $B_j=\sum_i r_{ij}(x_i-\mu_j)(x_i-\mu_j)^\top$ using the updated mean. With precision $P_j=\Sigma_j^{-1}$ the remaining objective is $(N_j^*\log\det P_j-\operatorname{tr}(P_j B_j))/2$. Its gradient is $(N_j^*P_j^{-1}-B_j)/2$. Since log determinant is concave, $\Sigma_j=B_j/N_j^*$ maximizes this term when $B_j$ is positive definite. Singular scatter requires regularization or another treatment. Repeat these EM steps.

The lab allows separate covariances, a flexible variant of shared-covariance MDA.

$$
p(x|c)=\sum_j a_{cj}\,\mathcal N(x;\mu_{cj},\Sigma_{cj}),\quad s_c=\log\pi_c+\log p(x|c)\tag{4}
$$

## Worked matrix example

$$
F_A=\begin{bmatrix}e^{-2}&e^{-2}\\e^{-8}&1\end{bmatrix},\quad a_A=\begin{bmatrix}1/2\\1/2\end{bmatrix}\tag{5}
$$

$$
[u_A,u_B]=\begin{bmatrix}e^{-2}&1\\(1+e^{-8})/2&e^{-2}\end{bmatrix}\tag{6}
$$

The queries are 0 and 2. Class A has unit-variance components centered at −2 and 2, and B has one at 0. A shared density factor cancels. With equal priors the first row selects B and the second selects A.

<details>
<summary>Check the arithmetic with scalar equations</summary>

Class A mixes unit Gaussians at $-2,2$ equally and B has one at 0. At zero their densities after dropping the common constant are $e^{-2}$ and 1. At 2 they are $(1+e^{-8})/2$ and $e^{-2}$. Equal priors select B then A.

</details>

## From fractional assignments to a matrix M-step

Work inside one class with $n_c$ training rows $X_c$ and $m$ Gaussian components. Let $R\in\mathbb R^{n_c\times m}$ contain the current responsibilities and write $N=R^\top\mathbf1_{n_c}$. For each component $j$ the expected complete-data objective contains a weighted sum of squared Mahalanobis distances. Differentiating in $\mu_j$ gives

$$
\sum_i R_{ij}\Sigma_j^{-1}(x_i-\mu_j)=0
\quad\Longrightarrow\quad
N_j\mu_j=\sum_i R_{ij}x_i.\tag{7}
$$

Stacking the means as rows of $M$ gives the updates

$$
a=N/n_c,\qquad M=\operatorname{diag}(N)^{-1}R^\top X_c.\tag{8}
$$

Writing $E_j=X_c-\mathbf1\mu_j^\top$ gives the covariance update $\Sigma_j=E_j^\top\operatorname{diag}(R_{:j})E_j/N_j$. Require $N_j>0$. A nearly empty component may need reinitialization or a covariance floor.

For a separate three-row training example, let the locations be $-2,0,2$. Assign the outer points fully to their nearer component and split the center equally. Both components have effective size $3/2$. The weighted sums in the figure yield centers $-4/3$ and $4/3$. If we forced the middle row into one group, that group alone would move toward the center.

### Trace one matrix entry

![One M-step with fractional membership. Responsibilities  Rᵀ (2 by 3) times Locations (3 by 1) gives Weighted sums (2 by 1). Row 1, column 1 gives −2.](../diagrams/matrix/18_mixture_discriminant_analysis.svg)

These illustrative responsibilities include hard assignments. Divide each weighted sum by the corresponding row sum of the left matrix.

## Further analysis

**Does the most likely component identify the most likely class?**

At one input, two components of class A contribute joint density values .26 and .25. The only component of B contributes .49. Compare class prediction with component prediction.

Let $u_j=p(x,z=j)$ include all prior weights for component $j$. Let $M_{jk}$ equal one when component $j$ belongs to class $k$ and zero otherwise. Marginalization gives

$$
P(Y=k\mid x)=\frac{(M^\top u)_k}{\mathbf1^\top u}.\tag{9}
$$

Class A wins .51 to .49 while the largest single contribution belongs to B. Given class A, its two responsibilities are $.26/.51$ and $.25/.51$. They sum to one within A, unlike the original joint contributions.

**Implementation problem.** Aggregate component scores with a membership matrix. Recover class probabilities and the conditional responsibilities within A.

[Companion problem set](../notebooks/18_mixture_discriminant_analysis.ipynb) · [Study note](../notes/18_mixture_discriminant_analysis.md#problems)

**Connection to [Softmax Regression](06_softmax_regression.md).** Compare normalizing one logit per class with normalizing a sum of component densities. Where does a log of a sum enter?

## Quick revision

**What to remember.** A class can have several centers. Component assignments are latent even when class labels are observed.

**Recall.** Which probabilities sum to one within each row?

<details>
<summary>Check your answer</summary>

Rows of $R_c$ sum over components of one class. Rows of $P$ sum over classes. The entrywise densities in $F_c$ are not probabilities over components.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/18_mixture_discriminant_analysis.ipynb)

## Notebook experiment

With the two gift modes rescaled to −2 and 2, where does a single Gaussian with the same mean and variance put the most density?

<details>
<summary>How to interpret the experiment</summary>

Both gift models have mean zero and variance $1+2^2=5$. Only the mixture has a dip near zero. Matching the first two moments can lose important information about the shape.

</details>

### From the example to a fitted model

The first class forms two outer clusters and the second occupies the middle. A single mean conceals this structure.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn mixture parameters and class frequencies using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Check whether splitting each class into more modes improves validation performance. One full Gaussian per class corresponds to a QDA-like rule.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider per-class mixtures of Gaussian densities. Use negative log probability of the observed class, $-\log p_y(x)$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

For $m$ components per class one full-covariance iteration costs $O(nmd^2+Kmd^3)$ time and $O(nm+Kmd^2)$ space. Use log-sum-exp, covariance floors and restarts. Components can collapse on single points or exchange labels. Compare against QDA.

## Check your understanding

1. Compute the responsibility of the right component of A at 2.
2. Move the outer clusters toward the center. Track when the second component stops helping. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

The equal weights and normalizing constants cancel. The right component gets $1/(1+e^{-8})\approx0.99966$ conditional on class A.

</details>

[Compare with Quadratic Discriminant Analysis (QDA)](17_qda.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
