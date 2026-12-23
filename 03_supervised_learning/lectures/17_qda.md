# 03.3e · Quadratic Discriminant Analysis (QDA)

**Module 03** · Supervised Learning · Syllabus 3e · [Open the notebook](../notebooks/17_qda.ipynb)  
**Prerequisite** · [Linear Discriminant Analysis (LDA)](16_lda.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#find-the-quadratic-decision-surface-explicitly) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Give each Gaussian class its own covariance. A broad class can win in both tails even when the class centers are identical.

**Could both tails of a measurement belong to the same class?**

![A narrow unit Gaussian dominates near zero. A Gaussian with standard deviation 2 dominates beyond the two crossings at about ±1.36.](../diagrams/17_qda.svg)

*With equal priors, classify the middle region as narrow and both tails as broad. The means alone contain no information about the class.*

## Recognize a class by its variability

Two machines cut rods to the same nominal length. One is precise and the other produces more unusually short and long rods. A rule based on which mean is closer cannot separate them. We need a score that includes spread.

Quadratic discriminant analysis (QDA) estimates a different covariance $\Sigma_c$ for each class. In one dimension let the class mean be $\mu_c$ and standard deviation $\sigma_c$. The Gaussian density is

$$
p(x\mid c)=\frac{1}{\sqrt{2\pi}\sigma_c}\exp\left[-\frac{(x-\mu_c)^2}{2\sigma_c^2}\right].\tag{1}
$$

A larger standard deviation reduces the height at the center but slows the decline in the tails. Both changes matter because the entire density must integrate to one.

### The terms in a score

Take logs and add the class log prior. A common constant cancels, leaving $\log\pi_c-\log\sigma_c-(x-\mu_c)^2/(2\sigma_c^2)$. With shared variance, the terms in $x^2$ cancel when comparing scores. With different variances, they remain. A quadratic difference can have two roots, so the same class can win at both extremes.

A covariance in $d$ dimensions needs $d(d+1)/2$ distinct entries. With 20 features and three classes that is 630 covariance entries for QDA versus 210 for LDA. When samples are scarce, estimating the extra parameters can increase validation error even if the training likelihood improves.

## Matrix form

For class $c$ center the $n\times d$ data as $R_c=X-\mathbf1_n\mu_c^\top$. Solve $\Sigma_c U_c=R_c^\top$. Each row’s squared Mahalanobis distance is a row sum of entrywise products. The score matrix has one column per class.

$$
d_c^2=(R_c\odot U_c^\top)\mathbf1_d\tag{2}
$$

$$
S_{:c}=(\log\pi_c-\tfrac12\log\det\Sigma_c)\mathbf1_n-\tfrac12d_c^2\tag{3}
$$

Unlike LDA, the quadratic term depends on the class. Compute one distance column per covariance, include the volume penalty, then choose the largest score across columns in each row.

### Keep the covariance terms that differ

Use one nonsingular Gaussian per class.

Taking the log of its normalizer $(2\pi)^{-d/2}|\Sigma_c|^{-1/2}$ leaves the determinant penalty after canceling the common constant. The exponent contributes the squared Mahalanobis distance. Subtract two class scores. The quadratic coefficient becomes $(\Sigma_0^{-1}-\Sigma_1^{-1})/2$, which vanishes for shared covariance. A broad class pays a peak-density penalty but its score decays more slowly in the tails.

$$
\delta_c(x)=\log\pi_c-\tfrac12\log|\Sigma_c|-\tfrac12(x-\mu_c)^\top\Sigma_c^{-1}(x-\mu_c)\tag{4}
$$

## Worked matrix example

$$
X=\begin{bmatrix}0\\2\end{bmatrix},\quad \Sigma_0=[1],\quad \Sigma_1=[4],\quad \mu_0=\mu_1=0\tag{5}
$$

$$
[d_0^2,d_1^2]=\begin{bmatrix}0&0\\4&1\end{bmatrix},\quad S=\begin{bmatrix}0&-\log 2\\-2&-\log 2-0.5\end{bmatrix}\tag{6}
$$

With equal priors, drop their shared log term. The narrow class wins at zero. At 2 the broad score is about −1.193, which exceeds −2. A distinct covariance per class needs more training data.

<details>
<summary>Check the arithmetic with scalar equations</summary>

With equal priors and zero means let variances be 1 and 4. The broad minus narrow score is $-\log 2-x^2/8+x^2/2=-\log 2+3x^2/8$. The narrow class wins at zero, the broad class at 2. Boundaries occur at $\pm\sqrt{8\log 2/3}$.

</details>

## Find the quadratic decision surface explicitly

Write $P_c=\Sigma_c^{-1}$ for a class precision matrix. Subtract class zero's log score from class one's. Expanding both centered quadratic forms and collecting equal powers gives

$$
\delta_1(x)-\delta_0(x)=x^\top A x+v^\top x+b,\tag{7}
$$

$$
\begin{aligned}
A&=\tfrac12(P_0-P_1),\qquad v=P_1\mu_1-P_0\mu_0,\\
b&=\log\frac{\pi_1}{\pi_0}-\tfrac12\log\frac{\det\Sigma_1}{\det\Sigma_0}
-\tfrac12(\mu_1^\top P_1\mu_1-\mu_0^\top P_0\mu_0).
\end{aligned}\tag{8}
$$

At equal covariances $A=0$ and the log determinant ratio vanishes. This recovers the LDA boundary. In two dimensions the cross term $2A_{12}x_1x_2$ allows the axes of a curved boundary to tilt.

For the broad class of the worked example, $P_1=1/4$. At $x=2$ the precision-scaled residual equals $1/2$, so its squared distance is $2(1/2)=1$. The log determinant penalty is $\log2$. The resulting score difference is $3/2-\log2>0$.

**Computation.** With $\Sigma_c=L_cL_c^\top$ the log determinant is $2\sum_j\log (L_c)_{jj}$. A triangular solve gives distances without a matrix inverse. Regularize a singular covariance before applying this density formula.

### Trace one matrix entry

![Scale residuals by class precision. Centered rows (2 by 1) times Two precisions (1 by 2) gives Scaled residuals (2 by 2). Row 2, column 2 gives 1/2.](../diagrams/matrix/17_qda.svg)

Multiply the highlighted value by its original residual 2 to obtain the squared distance for the broad class.

## Further analysis

**Can a single Gaussian class own both tails?**

Compare centered Gaussians with standard deviations 1 and 2 and equal priors. Find every decision boundary and determine which class wins between them.

For the narrow density $p_1$ and broad density $p_2$, the common normalizing constant cancels while the scale ratio remains.

$$
\log\frac{p_1(x)}{p_2(x)}=\log 2-\frac{3x^2}{8}.\tag{9}
$$

The narrow class wins for $|x|<\sqrt{8\log(2)/3}$. Farther away its faster exponential decay favors the broad class on both sides. A single affine score in one dimension cannot make this pair of class changes.

**Implementation problem.** Evaluate both log densities at the derived roots and at three points spanning the decision regions.

[Companion problem set](../notebooks/17_qda.ipynb) · [Study note](../notes/17_qda.md#problems)

**Connection to [Linear Discriminant Analysis (LDA)](16_lda.md).** Which terms cancel when both class variances are made identical?

## Quick revision

**What to remember.** Class-specific spreads can create curved boundaries even when the means coincide.

**Recall.** Why is the determinant term essential?

<details>
<summary>Check your answer</summary>

It lowers the peak density of a broad distribution. Without it, the broad class would win at every nonzero input in this example.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/17_qda.ipynb)

## Notebook experiment

At what lengths does the broader machine become more likely? Compare the height and width of the two densities.

<details>
<summary>How to interpret the experiment</summary>

In the center, a small measurement error is more likely under the precise machine. Beyond either dashed line the broad density is higher. Neither class has a single direction in which its score always wins.

</details>

### From the example to a fitted model

The two classes have the same center and different spreads. A model using only the difference of class means will struggle.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn priors, class means and separate covariances using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. At full regularization both covariances approach identity. Check which class loses recall when spread carries the signal.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider quadratic Gaussian discriminants. Use negative log probability of the observed class, $-\log p_y(x)$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

For $K$ classes the dense cost is $O(nd^2+Kd^3)$ time and $O(Kd^2)$ memory. Use log determinants and solves. Few observations per class make covariance estimates unstable. Shrink toward identity or pool with LDA.

## Check your understanding

1. Show why using only distance and omitting the determinant would favor the broad class almost everywhere here.
2. Make the two class spreads equal. Compare QDA with LDA on matched folds. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Without the determinant the broad-minus-narrow difference is $3x^2/8$, positive for every nonzero input. At zero the distance terms tie.

</details>

[Compare with Mixture Discriminant Analysis](18_mixture_discriminant_analysis.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
