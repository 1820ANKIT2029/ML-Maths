# 03.1d · Elastic Net Regression

**Module 03** · Supervised Learning · Syllabus 1d · [Open the notebook](../notebooks/04_elastic_net.ipynb)  
**Prerequisite** · [Lasso Regression (L1)](03_lasso_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#elastic-net-as-lasso-on-extra-rows) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Use elastic net when you want to remove weak features while sharing weight among correlated ones. The L1 part sets a threshold and the L2 part shrinks surviving weights.

**Can a model discard noise yet share weight between similar sensors?**

![The coefficient for alignment 0.3 reaches zero at a mixing fraction of 0.3. An alignment of 2 produces a constant coefficient of 1. The coefficient for 3 rises.](../diagrams/04_elastic_net.svg)

*With total penalty and column mean square both equal to 1, the middle curve stays flat because its numerator and denominator are both 2 − ρ.*

## Two controls for two different problems

Suppose temperature is informative, two thermometers measure it almost identically and another ten sensors are irrelevant. Lasso can remove the irrelevant sensors but may pick one thermometer arbitrarily. Ridge can stabilize the two thermometer weights but usually retains the irrelevant sensors. Elastic net puts both preferences into a single objective.

Let $\lambda$ be total penalty strength and $\rho$ the fraction allocated to the absolute-value term. Define $\lambda_1=\lambda\rho$ and $\lambda_2=\lambda(1-\rho)$. A single coordinate update has two distinct operations.

$$
u=\operatorname{sign}(c)\max(|c|-\lambda_1,0),
\qquad w_j^{new}=\frac{u}{a+\lambda_2}.\tag{1}
$$

Here $c=x_j^\top r/n$ measures alignment with the residual from the other columns and $a=x_j^\top x_j/n$. The first operation decides whether the feature survives. The second shrinks its surviving weight. For $a=1$, $c=0.3$, $\lambda=1$ and $\rho=0.5$, the first operation already gives zero.

### Why can correlated features move together?

Write the final residual as $e=y-Xw$. For two active coefficients with the same sign, the first-order equations are $x_j^\top e/n=\lambda_1\operatorname{sign}(w_j)+\lambda_2w_j$. Subtract one equation from the other. The signs cancel.

$$
\lambda_2(w_1-w_2)=(x_1-x_2)^\top e/n.\tag{2}
$$

When the columns coincide and $\lambda_2>0$, the weights must agree. At the pure lasso endpoint this argument no longer forces equality. The total strength is $\lambda$ and the absolute penalty fraction is $\rho$. Compare strengths only after checking whether the loss uses a sum or an average.

## Matrix form

For centered $X\in\mathbb R^{n\times d}$ and $y\in\mathbb R^n$, let $G=X^\top X/n$ and $c=X^\top y/n$. The total strength is $\lambda$ and the L1 fraction is $\rho\in[0,1]$. Use $S_t(u)=\mathrm{sign}(u)\max(|u|-t,0)$.

$$
J=\tfrac1{2n}\|y-Xw\|^2+\lambda\rho\|w\|_1+\tfrac{\lambda(1-\rho)}2\|w\|^2\tag{3}
$$

$$
w_j\leftarrow\frac{S_{\lambda\rho}(c_j-\sum_{k\ne j}G_{jk}w_k)}{G_{jj}+\lambda(1-\rho)}\tag{4}
$$

The numerator tests the contribution left after other columns have explained their share. The denominator adds curvature. For standardized, orthogonal features $G=I_d$, so every coordinate can be updated independently.

### Derive the combined penalty update

For column $x_j$ let $r$ exclude the contribution of all other columns from $y$.

In the one-coordinate objective the quadratic coefficient becomes $(x_j^\top x_j/n+\lambda(1-\rho))/2$. The linear term is $-ct$ with $c=x_j^\top r/n$.

Setting the derivative to zero on either side of the origin gives $t=\operatorname{sign}(c)(|c|-\lambda\rho)_+/(x_j^\top x_j/n+\lambda(1-\rho))$, where $(u)_+=\max(0,u)$. With a positive absolute penalty the kink sets small coefficients to zero. If both $x_j^\top x_j$ and $\lambda(1-\rho)$ vanish, the formula is undefined. Choose zero since that column contributes nothing to the fit.

For $\lambda>0$ and $0\le\rho<1$ strict convexity forces equal weights for identical columns by symmetry.

## Worked matrix example

$$
G=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad c=\begin{bmatrix}3\\0.3\end{bmatrix},\quad \lambda=1,\quad\rho=0.5\tag{5}
$$

$$
w=\frac1{1.5}\begin{bmatrix}3-0.5\\0\end{bmatrix}=\begin{bmatrix}5/3\\0\end{bmatrix}\tag{6}
$$

The weak coordinate falls below the threshold. The strong coordinate first loses 0.5 and then divides by 1.5. Off-diagonal entries of $G$ would couple the two updates.

### A mixing fraction that cancels out

With $x=(-1,1)$, $y=(-2,2)$, $\lambda=1$ and $\rho=0.5$, the alignment $x^\top y/n$ is 2 and mean square is 1. Subtract 0.5 and divide by $1+0.5$ to get 1. At $\rho=1$ the denominator returns to 1 and the threshold rises to 1, coincidentally giving the same answer.

## Elastic net as lasso on extra rows

Let $\lambda_1=\lambda\rho$ and $\lambda_2=\lambda(1-\rho)$. Attach $d$ artificial rows with zero responses. They express the preference for small weights in a form that a least-squares solver can read.

$$
\widetilde X=
\begin{bmatrix}X\\\sqrt{n\lambda_2}\,I_d\end{bmatrix},
\qquad
\widetilde y=\begin{bmatrix}y\\0_d\end{bmatrix}.\tag{7}
$$

The upper $n$ residuals are the original ones. The last $d$ residuals are $-\sqrt{n\lambda_2}\,w$. Their squared lengths add, so

$$
\frac{\|\widetilde y-\widetilde Xw\|^2}{2n}+\lambda_1\|w\|_1
=\frac{\|y-Xw\|^2}{2n}+\frac{\lambda_2}{2}\|w\|^2+\lambda_1\|w\|_1.\tag{8}
$$

Keep the denominator $2n$ in this identity. A solver that averages over all $n+d$ augmented rows requires an L1 coefficient of $n\lambda_1/(n+d)$.

The new Gram matrix divided by $n$ is $G+\lambda_2 I_d$. For the orthogonal example its diagonal is 1.5. The first coordinate obeys $1.5w_1=3-0.5=2.5$. The second is inactive because $0.3<0.5$. The added rows explain how a positive L2 component restores a unique minimizer on the penalized coordinates.

### Trace one matrix entry

![Solve the post-threshold system. G + 0.5 I (2 by 2) times Weights w (2 by 1) gives Thresholded c (2 by 1). Row 1, column 1 gives 5/2.](../diagrams/matrix/04_elastic_net.svg)

The diagonal multiplies the surviving first weight by 1.5. Thresholding happened before this solve.

## Further analysis

**Why do correlated features tend to receive similar weights?**

Bound the difference of two nonzero, same-sign elastic net coefficients using the residual norm and the distance between their feature columns.

Write $r=y-Xw$ and use penalty $\lambda_1\|w\|_1+\lambda_2\|w\|^2/2$ with $\lambda_2>0$ and half-sum loss. Stationarity gives $x_j^\top r=\lambda_1\operatorname{sign}(w_j)+\lambda_2 w_j$ for active column $x_j$. Subtract the equations for columns $j,k$ with the same sign.

$$
|w_j-w_k|=\frac{|(x_j-x_k)^\top r|}{\lambda_2}\le\frac{\|x_j-x_k\|\|r\|}{\lambda_2}.\tag{9}
$$

The absolute-value derivatives cancel. Identical columns therefore share weight equally. Without a quadratic penalty this bound disappears.

**Implementation problem.** Solve the active equations for two close columns. Check positivity, stationarity and the bound.

[Companion problem set](../notebooks/04_elastic_net.ipynb) · [Study note](../notes/04_elastic_net.md#problems)

**Connection to [Lasso Regression (L1)](03_lasso_regression.md).** Why does the same-sign bound stop being informative at the pure lasso endpoint?

## Quick revision

**What to remember.** Elastic net combines thresholding with a smooth penalty that stabilizes correlated weights.

**Recall.** What happens at the two endpoints of the mixing fraction?

<details>
<summary>Check your answer</summary>

At $\rho=1$ this is lasso. At $\rho=0$ this is ridge with loss averaged over rows. In the sum-of-squares convention of lesson 02 the corresponding ridge penalty is $n\lambda$.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/04_elastic_net.ipynb)

## Notebook experiment

Why did all three mixing fractions give the same answer in the worked example? Try a weak and a strong signal too.

<details>
<summary>How to interpret the experiment</summary>

For alignment 2 the update simplifies to $(2-\rho)/(2-\rho)=1$. The other curves reveal that increasing the L1 fraction can erase a weak feature while reducing shrinkage of a strong one.

</details>

### From the example to a fitted model

Imagine estimating output from ten sensor readings. The first two measure nearly the same signal, the third contributes independently, and the rest add noise. Coefficient stability and prediction quality can tell different stories.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn penalized coefficients using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Fix total strength and compare the balance of coefficients on sensors one and two.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider linear functions with combined L1 and L2 penalties. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

Cached residual updates use $O(nd)$ time per sweep and $O(n+d)$ extra space. Scale first. Check convergence warnings when predictors are nearly duplicates. Tune total strength and mixing separately since changing both obscures the effect.

## Check your understanding

1. Repeat with alignment $x^\top y/n=3$. Which endpoint now shrinks the slope more?
2. Make the first two sensors exact copies. Compare their weights across mixing fractions. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

For $\rho=0$ the slope is $3/2$. For $\rho=1$ it is $3-1=2$. In this example the L2 endpoint shrinks more. Near zero the L1 endpoint can instead eliminate a coefficient.

</details>

[Compare with Bayesian Linear Regression](08_bayesian_linear_regression.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
