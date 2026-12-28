# 03.1f · Softmax Regression

**Module 03** · Supervised Learning · Syllabus 1f · [Open the notebook](../notebooks/06_softmax_regression.ipynb)  
**Prerequisite** · [Logistic Regression](05_logistic_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#derive-the-softmax-jacobian-and-batch-gradient) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Choose one of several mutually exclusive classes. Softmax converts a row of scores into probabilities that add to one. The most probable class has the largest score.

**How do three competing classes share one unit of probability?**

![Softmax exponentiates logits 0, log 2 and 0 to weights 1, 2 and 1. Dividing by their sum gives 25%, 50% and 25%.](../diagrams/06_softmax_regression.svg)

*The score difference log 2 gives Shipping twice the weight of either rival. All three probabilities use the same denominator.*

## One decision among several possible classes

Route a message to billing, shipping or returns. Exactly one team owns the ticket. Three independent binary probabilities could sum to 1.7. Softmax gives each class a score and divides its positive weight by the total weight of all classes.

For $d$ features and $K$ teams, put one weight vector in each row of $W\in\mathbb R^{K\times d}$. Then $z=Wx+b$ has $K$ entries. Exponentiation ensures every weight is positive. Dividing by their sum ensures all probabilities add to one.

### What changes when a rival score increases?

Keep the first two scores fixed at zero. Raise the third from zero to $\log 2$. Its weight doubles, so the denominator changes from 3 to 4. Each unchanged team drops from $1/3$ to $1/4$. Yet the odds between those two teams stay fixed because the denominator cancels.

$$
\frac{p_j}{p_k}=\frac{e^{z_j}}{e^{z_k}}=e^{z_j-z_k}.\tag{1}
$$

If the correct team is returns, its target vector is $(0,0,1)$. The gradient below subtracts this target from the predicted probabilities. Gradient descent raises the correct score and lowers competitors in proportion to the probability assigned to each. For a batch of $n$ examples with rows of probabilities $P$ and one-hot labels $Y$, the weight gradient is $(P-Y)^\top X/n$.

### A numerical safeguard

Subtract the largest logit $m$ from every score. The common factor $e^{-m}$ cancels. The largest exponential is now one, so even a score of 1000 will not cause exponential overflow. If several teams may own the same ticket, reconsider the one-class assumption.

## Matrix form

For $n$ rows, $d$ features including an intercept and $K$ classes, use $X$ of size $n\times d$ and $W$ of size $K\times d$. Scores $Z$, probabilities $P$ and one-hot targets $Y$ all have size $n\times K$.

$$
Z=XW^\top,\qquad P_{ik}=\frac{e^{Z_{ik}}}{\sum_{j=1}^K e^{Z_{ij}}}\tag{2}
$$

$$
L=-\tfrac1n\sum_{i,k}Y_{ik}\log P_{ik},\qquad \nabla_W L=\tfrac1n(P-Y)^\top X\tag{3}
$$

A single row contributes the outer product $(p_i-y_i)x_i^\top$, with one row per class and one column per feature. Summing these matrices and dividing by $n$ gives the batch gradient.

### Differentiate the multiclass loss

Use affine scores $z_k=w_k^\top x$ with an intercept feature.

For the correct class $y$, $\ell=-\log p_y=-z_y+\log\sum_j e^{z_j}$.

Differentiating the first term gives the negative indicator.

The second gives $e^{z_k}/\sum_j e^{z_j}$.

Multiply their sum by $x$ for the gradient of $w_k$. Pairwise log odds are $z_j-z_k$, so class ties lie on hyperplanes.

Adding the same vector to all weights cancels from every probability. Fix one class's entire parameter vector at zero to remove the common shift. An L2 penalty on slopes alone still permits a common shift in all intercepts. Constraining the intercepts to sum to zero removes that remaining shift.

$$
p_k=\exp(z_k)/\sum_j\exp(z_j),\qquad \partial\ell/\partial z_k=p_k-\mathbf1[y=k]\tag{4}
$$

## Worked matrix example

$$
Z=\begin{bmatrix}0&\log 2&0\\0&0&0\end{bmatrix},\quad \exp(Z)=\begin{bmatrix}1&2&1\\1&1&1\end{bmatrix}\tag{5}
$$

$$
P=\begin{bmatrix}1/4&1/2&1/4\\1/3&1/3&1/3\end{bmatrix}\tag{6}
$$

Divide the first row by 4 and the second by 3. If the first case belongs to class three, its unaveraged score gradient is $(1/4,1/2,-3/4)$. Its entries sum to zero.

<details>
<summary>Check the arithmetic with scalar equations</summary>

For logits $(0,\log 2,0)$ the exponentials are $(1,2,1)$. Their sum is 4, so $p=(1/4,1/2,1/4)$. If the last class is correct, loss is $\log 4$ and the score gradient is $(1/4,1/2,-3/4)$. Its sum vanishes.

</details>

## Derive the softmax Jacobian and batch gradient

Consider one observation with column of logits $z$. Put $s=\sum_j e^{z_j}$ and $p_k=e^{z_k}/s$. The denominator depends on every score. The quotient rule gives

$$
\frac{\partial p_k}{\partial z_l}
=\frac{\mathbf1[k=l]e^{z_k}s-e^{z_k}e^{z_l}}{s^2}
=p_k(\mathbf1[k=l]-p_l).\tag{7}
$$

Thus the $K\times K$ Jacobian is $J_p=\operatorname{diag}(p)-pp^\top$. For a one-hot target $y$, write the loss as $\log s-y^\top z$. The gradient is $p-y$ and the Hessian is $J_p$. Its quadratic form is a weighted variance,

$$
v^\top J_p v=\sum_k p_k v_k^2-\left(\sum_k p_k v_k\right)^2\ge0.\tag{8}
$$

The vector of ones is a null direction. All probabilities remain unchanged after adding the same number to every score.

For the two rows in the numerical example, choose the third and first classes as correct. To isolate the intercept update, multiply the transposed error table by a column of ones. The two unaveraged error rows are $(1/4,1/2,-3/4)$ and $(-2/3,1/3,1/3)$. Their sum is $(-5/12,5/6,-5/12)^\top$. Dividing by two gives the bias gradient. Replacing that ones column by any feature column gives the corresponding column of $\nabla_W L$.

### Trace one matrix entry

![Sum classification errors for each bias. Transposed errors (3 by 2) times Ones (2 by 1) gives Bias sum (3 by 1). Row 2, column 1 gives 5/6.](../diagrams/matrix/06_softmax_regression.svg)

Both rows allocate probability to the second class even though neither target does. Descent lowers that bias.

## Further analysis

**Which direction can a softmax model never identify?**

Show that the softmax log-loss Hessian has a zero eigenvalue. For finite scores, characterize all its null vectors.

Let $p$ be the class probabilities for one example and $v$ any perturbation of its scores. The curvature is $H=\operatorname{diag}(p)-pp^\top$. With $\bar v=\sum_jp_jv_j$,

$$
v^\top Hv=\sum_jp_jv_j^2-\bar v^2=\sum_jp_j(v_j-\bar v)^2.\tag{9}
$$

Every finite score gives a positive probability. Thus curvature vanishes exactly for constant shifts. Fixing a reference logit removes this ambiguity because scores then specify differences from a known origin.

**Implementation problem.** Form a three-class Hessian. Test the constant direction, its numerical rank, and a nonconstant direction.

[Companion problem set](../notebooks/06_softmax_regression.ipynb) · [Study note](../notes/06_softmax_regression.md#problems)

**Connection to [Logistic Regression](05_logistic_regression.md).** Set one of two class scores to zero. Which single parameter now controls their odds?

## Quick revision

**What to remember.** Softmax couples competing classes through one denominator. Only score differences affect the probabilities.

**Recall.** Why is subtracting the largest score in each row safe?

<details>
<summary>Check your answer</summary>

All exponentials in that row acquire the same positive factor, which cancels during normalization. The largest exponential becomes one.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/06_softmax_regression.ipynb)

## Notebook experiment

Sweep just the returns score. What happens to the other teams when one team's probability rises?

<details>
<summary>How to interpret the experiment</summary>

Billing and shipping both lose probability as returns becomes likely. Shipping stays exactly twice as probable as billing throughout the sweep. A change in other classes can alter a probability even when that class's own score is constant.

</details>

### From the example to a fitted model

Three classes have different centers but the same tilted Gaussian spread. Overlap makes some errors unavoidable.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn one score vector per class using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Inspect which classes are confused. Stronger regularization can flatten probabilities even when the winning class stays the same.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1,2\}$, consider normalized exponentials of affine scores. Use negative log probability of the observed class, $-\log p_y(x)$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

For $K$ classes a dense batch costs $O(ndK)$ time and $O(nK+dK)$ additional storage. Subtract the row maximum before exponentiation. Inspect per-class confusion when a common class dominates. Overlapping labels require separate binary outputs.

## Check your understanding

1. Show that the two-class case reduces to a sigmoid of a score difference.
2. Multiply all logits by 3. Compare accuracy and negative log likelihood. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Divide numerator and denominator of $e^{z_1}/(e^{z_0}+e^{z_1})$ by $e^{z_1}$ to obtain $1/(1+e^{-(z_1-z_0)})$.

</details>

[Compare with Linear Discriminant Analysis (LDA)](16_lda.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
