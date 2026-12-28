# 03.4a · Support Vector Machines (SVM)

**Module 03** · Supervised Learning · Syllabus 4a · [Open the notebook](../notebooks/19_svm.ipynb)  
**Prerequisite** · [Logistic Regression](05_logistic_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#identify-which-rows-determine-the-separating-plane) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

A support vector machine chooses a separating plane with a wide margin. It pays a hinge penalty for points inside the margin, including correctly classified points that are too close.

**Which examples determine the width of a linear separator?**

![For a separator at x = 0, the nearest points at −1 and 1 set the boundaries of the margin. The outer points at −2 and 2 lie beyond it.](../diagrams/19_svm.svg)

*At slope 1 and intercept 0, the signed scores of the two inner points are exactly one. The distance between the two dashed lines is 2.*

## A separator with room for small changes

Several lines can separate two groups of training points perfectly. If a future measurement shifts a little, the line closest to the training points may change their labels. A linear support vector machine prefers a wide gap and allows violations when a perfect gap is unreasonable.

Let $f(x)=w^\top x+b$ and label the classes $-1,+1$. The sign gives the decision. Multiplying $w$ and $b$ by 100 preserves every decision while making each raw score 100 times larger. The perpendicular distance to the boundary is $|f(x)|/\|w\|$, which is unchanged by this rescaling.

### Interpret the signed margin

The product $m=yf(x)$ combines correctness and score. Put the margin planes at scores $+1$ and $-1$.

| Signed score $m$ | Prediction | Hinge cost |
|---|---|---:|
| 1.4 | Correct, beyond the margin | 0 |
| 0.4 | Correct, inside the margin | 0.6 |
| 0 | Exactly on the boundary | 1 |
| −0.4 | Incorrect | 1.4 |

Support vectors have nonzero coefficients in the fitted dual representation. They lie on the margin or violate it in the usual soft-margin solution. Points strictly beyond the margin contribute zero hinge gradient. The parameter $C$ controls the cost of violations relative to keeping $w$ small. Raising $C$ puts more pressure on correcting violations, even from noisy labels.

## Matrix form

Let $X\in\mathbb R^{n\times d}$, $y_i\in\{-1,1\}$, $w\in\mathbb R^d$ and $D=\operatorname{diag}(y)$. The vector $m$ contains the signed scores. The positive part $[u]_+$ clips negative entries to zero. The intercept $b$ is unpenalized.

$$
f=Xw+b\mathbf1_n,\qquad m=Df,\qquad \hat y=\operatorname{sign}(f)\tag{1}
$$

$$
\min_{w,b}\ \tfrac12w^\top w+C\mathbf1_n^\top[\mathbf1_n-m]_+\tag{2}
$$

Multiplying by $D$ flips scores for negative labels. Now a single test, $m_i\ge1$, identifies zero hinge loss for either class. For nonzero $w$, the geometric distance to the separator is $|f_i|/\|w\|$.

### Convert the geometric gap to a training objective

Encode labels as $\pm1$. Moving $x$ a distance $t$ along $w/\|w\|$ changes the score by $t\|w\|$. The planes with scores $-1,1$ are therefore $2/\|w\|$ apart.

For separable data require signed scores at least one and maximize the gap by minimizing squared norm. Allow nonnegative slack $\xi_i$ with $y_i f_i\ge1-\xi_i$. Its smallest feasible value is the positive part of $1-y_i f_i$.

With $C>0$ the convex objective chooses this value. Away from the kink only margin violations contribute $-Cy_ix_i$ to the weight gradient.

## Worked matrix example

$$
X=\begin{bmatrix}-2\\-1\\1\\2\end{bmatrix},\quad y=\begin{bmatrix}-1\\-1\\1\\1\end{bmatrix},\quad w=0.5,\quad b=0\tag{3}
$$

$$
m=\begin{bmatrix}1\\0.5\\0.5\\1\end{bmatrix},\quad[\mathbf1_4-m]_+=\begin{bmatrix}0\\0.5\\0.5\\0\end{bmatrix}\tag{4}
$$

All labels are correct. At $C=1$ the objective is $0.125+1=1.125$. At $w=1$, all four hinge losses vanish and the objective falls to $0.5$. The two inner rows touch the margin planes and the gap is $2/\|w\|=2$.

### What happens at the hinge?

Throughout $1/2<w<1$ with $b=0$, the outer points have no loss and the inner two each cost $1-w$. Hence $J(w)=w^2/2+2C(1-w)$ in this interval. At $C=1$ its derivative $w-2$ is negative. For $w>1$ the derivative is $w>0$. The kink at $w=1$ is the best point on this slice.

## Identify which rows determine the separating plane

For signed margins $m_i=y_i(x_i^\top w+b)$, define $a_i=1$ when $m_i<1$, $a_i=0$ when $m_i>1$, and choose $a_i\in[0,1]$ at a tie. A hinge subgradient with respect to the margin is $-a_i$. Stationarity of the convex objective requires a choice of these slopes satisfying

$$
0=w-CX^\top Da,\qquad 0=-C\mathbf1^\top Da.\tag{5}
$$

Writing $\alpha=Ca$ gives $w=X^\top D\alpha$ and $y^\top\alpha=0$. The second equality is a balance condition induced by the unpenalized intercept. A point strictly outside the margin must have $\alpha_i=0$. A point strictly inside must have $\alpha_i=C$. A point on the margin can contribute any amount between these bounds that satisfies both equations.

For the four-point example take $C=1$, $w=1$ and $b=0$. Then the margins are $(2,1,1,2)^\top$. The choice $\alpha=(0,1/2,1/2,0)^\top$ respects all constraints. The two inner contributions sum to $1$ and the signed multipliers sum to zero. We have proved optimality directly, without searching a grid of slopes.

The normal vector is fixed after training. Substituting it into the query score gives $f(x)=\sum_i\alpha_i y_i x_i^\top x+b$. Only rows with nonzero multipliers contribute to this sum. This observation is the starting point for the kernel SVM.

### Trace one matrix entry

![Recover the slope from two support vectors. Xᵀ (1 by 4) times Signed weights (4 by 1) gives Slope w (1 by 1). Row 1, column 1 gives 1.](../diagrams/matrix/19_svm.svg)

Both inner points contribute 1/2. The outer points have zero multipliers, so neither contributes to this slope.

## Further analysis

**How does a soft margin become a hard margin?**

Use points $(-1,-1)$ and $(1,1)$ where each pair gives input and class label. Derive the optimal slope as a function of the sum-loss penalty C. Determine when zero hinge loss is attained.

The summed hinge loss is convex and even in the intercept for fixed slope $w$, so zero is an optimal intercept. At that value both signed scores equal $w$. The objective becomes

$$
J(w)=w^2/2+2C\max(0,1-w),\qquad w^*=\min(2C,1).\tag{6}
$$

Below one the derivative is $w-2C$. Above one the penalty vanishes and the quadratic increases. Thus the solution reaches the hard-margin slope at $C=1/2$. Further increasing $C$ changes neither the slope nor the predictions. This threshold uses a sum of losses. Averaging the losses changes the scale of $C$.

**Implementation problem.** Minimize the one-dimensional objective over a grid for three values of C. Check both the slope and the resulting margin.

[Companion problem set](../notebooks/19_svm.ipynb) · [Study note](../notes/19_svm.md#problems)

**Connection to [Logistic Regression](05_logistic_regression.md).** Compare loss gradients for the two models after a correct classification reaches unit margin.

## Quick revision

**What to remember.** The margin measures separation in scaled feature space. A correct classification can still lie inside the margin.

**Recall.** Why does doubling every coefficient leave the decisions unchanged but change the objective?

<details>
<summary>Check your answer</summary>

The signs of the scores stay fixed. The norm penalty grows fourfold and the signed scores double, which can move points into or out of the zero-loss region.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/19_svm.ipynb)

## Notebook experiment

If we keep the intercept at zero, how does the preferred slope respond to a cheaper violation penalty?

<details>
<summary>How to interpret the experiment</summary>

With high violation cost the optimum reaches the slope needed to put every row on or beyond the margin. With lower cost a smaller weight can be preferable even though some correct predictions incur loss.

</details>

### From the example to a fitted model

A binary outcome depends on two measurements through linear log odds. Drawing random labels makes even the true decision rule imperfect.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{7}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn support vectors, weights and intercept using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Compare the number of support vectors across C. A point may be classified correctly while still incurring hinge loss.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider affine maximum-margin separators. Use hinge loss $\max(0,1-yf(x))$. Convert the binary labels to $\{-1,1\}$ for this derivation. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{8}
$$

</details>

## Cost and failure modes

A primal subgradient pass costs $O(nd)$ time and $O(d)$ extra storage. Scale coordinates. Large C makes outliers expensive. Check the fraction inside the margin and consider a nonlinear kernel for systematic errors.

## Check your understanding

1. At what positive C do the two candidate weights tie?
2. Flip the label of one distant point and compare the separators at two values of C. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

At slope 1 the objective is $1/2$. At slope $1/2$ it is $1/8+C$. Equality gives $C=3/8$. This compares two candidates only.

</details>

[Compare with Kernel SVM (RBF, Polynomial, Sigmoid)](21_kernel_svm.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
