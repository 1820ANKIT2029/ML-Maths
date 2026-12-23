# 03.1e · Logistic Regression

**Module 03** · Supervised Learning · Syllabus 1e · [Open the notebook](../notebooks/05_logistic_regression.ipynb)  
**Prerequisite** · [Linear Regression](01_linear_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#why-the-transpose-and-the-curvature-both-appear) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Predict the probability of a binary outcome. A linear score represents log odds, a sigmoid maps it to a probability, and a threshold turns the probability into a decision.

**How does a linear score become a probability of a late delivery?**

![A sigmoid rises from near zero to near one. A score of zero gives probability 0.5, and a score of 1.25 gives approximately 0.777.](../diagrams/05_logistic_regression.svg)

*The single-observation update moves the score from 0 to 1.25. The probability increases by about 28 percentage points.*

## From a delivery time to the chance of being late

A dispatcher wants to warn a customer when a delivery is likely to miss its deadline. The training label is $y=1$ for late and $y=0$ for on time. A line can output −0.2 or 1.3, so we need a way to turn a score into a probability.

### Probability, odds and log odds

Let $p$ be the chance of arriving late. The odds $p/(1-p)$ compare late trips with on-time trips. A probability of 0.8 means four late trips for each on-time trip in the long run. Taking a logarithm maps positive odds onto the whole real line. Model this quantity using a linear score $z=b+w^\top x$.

$$
\log\frac{p}{1-p}=z
\ \Longrightarrow\ p=e^z(1-p)
\ \Longrightarrow\ p(1+e^z)=e^z
\ \Longrightarrow\ p=\frac{1}{1+e^{-z}}.\tag{1}
$$

Adding $\log 2$ to the score doubles the odds. Starting from $p=0.5$ this gives $2/3$, while starting from $p=0.8$ it gives $8/9$. A fixed coefficient therefore has a changing effect on probability.

### Why a confident mistake is expensive

The likelihood of the observed label is $p$ for a late trip and $1-p$ otherwise. We multiply these probabilities for independent trips. Taking a negative log converts the product into a sum to minimize.

| Predicted chance of delay | Loss if late | Loss if on time |
|---|---:|---:|
| 0.5 | 0.693 | 0.693 |
| 0.9 | 0.105 | 2.303 |
| 0.99 | 0.010 | 4.605 |

The model estimates a probability. The dispatcher separately chooses a threshold. Moving the threshold changes the warning policy without changing any fitted weight.

## Matrix form

Let $X\in\mathbb R^{n\times d}$ include the intercept column. Both $p$ and $y$ are $n$-vectors. Apply the sigmoid entrywise. The gradient below is for mean binary cross-entropy.

$$
z=Xw,\quad p=\sigma(z),\quad \sigma(t)=1/(1+e^{-t})\tag{2}
$$

$$
\nabla L=\tfrac1n X^\top(p-y),\quad w_{\rm new}=w-\eta\nabla L\tag{3}
$$

For one label the loss is $\log(1+e^{z_i})-y_i z_i$. Differentiating in $z_i$ gives $p_i-y_i$. Multiplication by $X^\top$ then accumulates the contribution of every row to every coefficient.

### From the likelihood to the gradient

Include an intercept in $x$. Assuming linear log odds gives $p/(1-p)=e^z$, hence $p=e^z/(1+e^z)$. A Bernoulli observation has likelihood $p^y(1-p)^{1-y}$. Take negative logs, substitute $\log p=z-\log(1+e^z)$ and $\log(1-p)=-\log(1+e^z)$ to get $\ell=\log(1+e^z)-yz$. Its derivative is $p-y$. The Hessian $X^\top\operatorname{diag}(p_i(1-p_i))X/n$ is positive semidefinite.

A linear decision boundary occurs at any fixed probability threshold.

## Worked matrix example

$$
X=\begin{bmatrix}1&2\\1&-1\end{bmatrix},\quad y=\begin{bmatrix}1\\0\end{bmatrix},\quad w=\begin{bmatrix}0\\0\end{bmatrix}\tag{4}
$$

$$
\nabla L=\tfrac12\begin{bmatrix}1&1\\2&-1\end{bmatrix}\begin{bmatrix}-0.5\\0.5\end{bmatrix}=\begin{bmatrix}0\\-0.75\end{bmatrix}\tag{5}
$$

Both starting probabilities are 0.5. Opposite errors cancel in the intercept but reinforce each other in the slope. At step size 0.5 the new weights are $(0,0.375)^\top$. The opening diagram uses just the first observation. Compare the two updates below.

### Compare a single observation with the batch

At $x=(1,2)$, $w=(0,0)$ and $y=1$, the probability is $1/2$, loss $\log 2$ and gradient $(-0.5,-1)$. Subtracting half the gradient gives $(0.25,0.5)$. The new score is $1.25$ and probability about $0.7773$.

## Why the transpose and the curvature both appear

For a batch, write the mean negative log likelihood as a scalar made from $n$ logits.

$$
L(w)=\frac1n\left[\mathbf1_n^\top\log(1+\exp(Xw))-y^\top Xw\right].\tag{6}
$$

The log and exponential act elementwise. Let $dw$ be a small change in the $d$ weights. The corresponding change in logits is $dz=X\,dw$. The chain rule gives

$$
dL=\frac{(p-y)^\top dz}{n}
=\frac{(p-y)^\top X\,dw}{n}
=\left[\frac{X^\top(p-y)}{n}\right]^\top dw.\tag{7}
$$

Transposing the row multiplying $dw$ gives the gradient column. The Jacobian of the elementwise sigmoid is diagonal, $D=\operatorname{diag}(p_i(1-p_i))$. Differentiating again yields

$$
H=\frac{X^\top D X}{n},\qquad
v^\top H v=\frac{\|D^{1/2}Xv\|^2}{n}\ge0.\tag{8}
$$

For the two starting rows $D=I_2/4$ and $H=\frac18\left[\begin{smallmatrix}2&1\\1&5\end{smallmatrix}\right]$. A slope change therefore also affects the intercept gradient. This coupling is why a Newton update solves a system.

**Existence check.** These two labels are separable. Taking $w=(0,t)^\top$ sends the two scores to $2t$ and $-t$. Their losses approach zero as $t\to\infty$ but never reach it for finite $t$. Convexity guarantees no misleading local minimum, yet a finite minimizer still needs appropriate conditions.

### Trace one matrix entry

![How two errors combine. Xᵀ (2 by 2) times p − y (2 by 1) gives Summed gradient (2 by 1). Row 2, column 1 gives −3/2.](../diagrams/matrix/05_logistic_regression.svg)

The slope contributions reinforce each other. Divide by the batch size to obtain the mean gradient −0.75.

## Further analysis

**Why might perfect classification have no finite maximum likelihood estimate?**

Place examples at minus one and plus one with labels zero and one. With no intercept, decide whether a finite coefficient minimizes logistic loss. Explain what a positive quadratic penalty changes.

For slope $w$ both examples assign probability $\sigma(w)$ to their correct label, where $\sigma(t)=1/(1+e^{-t})$. Their summed loss and derivative are

$$
J(w)=2\log(1+e^{-w}),\qquad J'(w)=-\frac{2}{1+e^w}.\tag{9}
$$

Every positive slope classifies both correctly. Yet the derivative remains negative at every finite slope. The loss approaches zero as $w$ grows and never reaches it. A tiny gradient can therefore coexist with a coefficient that keeps growing.

Adding $\lambda w^2/2$ changes the derivative to $J'(w)+\lambda w$. For $\lambda>0$ it is strictly increasing, negative at zero and eventually positive. Its unique root is a finite minimum.

**Implementation problem.** Evaluate loss and derivative at increasing slopes using stable logarithms. Locate a sign change of the penalized derivative.

[Companion problem set](../notebooks/05_logistic_regression.ipynb) · [Study note](../notes/05_logistic_regression.md#problems)

**Connection to [Support Vector Machines (SVM)](19_svm.md).** On the same two separable points, why does hinge loss stop decreasing while logistic loss continues to fall?

## Quick revision

**What to remember.** A sigmoid turns a score into a probability. The decision threshold depends on error costs.

**Recall.** Does changing the decision threshold change the fitted probabilities?

<details>
<summary>Check your answer</summary>

No. It changes which probabilities trigger a positive decision. The likelihood and fitted weights stay fixed.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/05_logistic_regression.ipynb)

## Notebook experiment

Compare one gradient update for a late and an on-time trip at the same score. Which prediction needs the larger correction at score 4?

<details>
<summary>How to interpret the experiment</summary>

At score 4 the probability is about 0.982. An on-time label gives a positive derivative near 0.982, so descent lowers the score. A late label gives a small negative derivative around −0.018. The same input can demand very different corrections.

</details>

### From the example to a fitted model

A binary outcome depends on two measurements through linear log odds. Drawing random labels makes even the true decision rule imperfect.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn log odds coefficients using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Smaller C means stronger shrinkage. Compare predictions near the boundary and consider whether accuracy captures probability quality.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider sigmoids of affine scores. Use negative log probability of the observed class, $-\log p_y(x)$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

One full gradient costs $O(nd)$ time and $O(n+d)$ extra memory. Use logaddexp for large scores. Perfect separation can send unpenalized weights to infinity. Regularize and check probability calibration if decisions have unequal costs.

## Check your understanding

1. Derive the decision threshold if a missed late delivery costs four times a false alarm.
2. Use out-of-fold probabilities to compare thresholds 0.2 and 0.5 under the stated costs. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

With calibrated late probability $p$, a warning costs $1-p$ in expectation. Staying silent costs $4p$. Warn when $1-p<4p$, so the threshold is $1/5$. At equality either action has the same expected cost.

</details>

[Compare with Softmax Regression](06_softmax_regression.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
