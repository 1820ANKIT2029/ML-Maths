# 02.10 · Numerical methods for learning algorithms

[Module 02](../README.md) · [Notebook](../notebooks/10_numerical_methods.ipynb) · [Revision](../REVISION.md)

**Two classifiers give identical probabilities on paper. Why does one return infinity?** A formula specifies a real number. The order in which a computer evaluates it determines which intermediate numbers must fit in memory. Separate two questions. How sensitive is the answer to small input changes? How much extra error does the algorithm introduce?

## When a small change in the data matters

For an invertible square matrix $A$, let $Ax=b$ and $A(x+\Delta x)=b+\Delta b$. Subtraction gives $\Delta x=A^{-1}\Delta b$. For $x\ne0$, the Euclidean norm and its induced matrix norm give

$$
\frac{\|\Delta x\|_2}{\|x\|_2}
\le\frac{\|A^{-1}\|_2\|\Delta b\|_2}{\|x\|_2}
\le\underbrace{\|A^{-1}\|_2\|A\|_2}_{\kappa_2(A)}
\frac{\|\Delta b\|_2}{\|b\|_2}.
$$

The second inequality uses $\|b\|_2\le\|A\|_2\|x\|_2$. This is a worst-case bound for changes in $b$ with $A$ fixed. To see how the [singular values](02_matrix_decompositions.md) enter, write $A=U\Sigma V^\top$. For a unit vector $x$ the coordinates $c=V^\top x$ have squared sum one. Thus $\|Ax\|_2^2=\sum_j\sigma_j^2c_j^2\le\sigma_{\max}^2$, with equality for a leading right singular vector. Applying this argument to $A^{-1}=V\Sigma^{-1}U^\top$ gives $\|A^{-1}\|_2=1/\sigma_{\min}$. Their product is $\kappa_2(A)=\sigma_{\max}/\sigma_{\min}$.

Take $A=\operatorname{diag}(1,10^{-6})$ and $b=(1,0)^\top$. The solution is $(1,0)^\top$. Adding $10^{-6}$ to the second entry of $b$ changes the solution to $(1,1)^\top$. The relative change in the solution is one. A perturbation of the same size along the first coordinate changes the solution by just $10^{-6}$.

For a tall full-column-rank design $X$, the eigenvalues of $X^\top X$ are $\sigma_j(X)^2$. Thus $\kappa_2(X^\top X)=\kappa_2(X)^2$. Forming normal equations can lose accuracy before solving starts. Use QR or SVD for least squares. Adding ridge regularization changes the statistical objective as well as the conditioning.

## Stable softmax and cross-entropy

Let $z\in\mathbb R^K$ be finite logits for one example. Factor $e^m$ out of the exponential sum, where $m=\max_j z_j$.

$$
\operatorname{LSE}(z)=\log\sum_j e^{z_j}
=m+\log\sum_j e^{z_j-m},\qquad
p_i=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}}.
$$

Every exponential is at most one and at least one equals one. If the correct class is $c$, compute its loss directly as

$$
-\log p_c=(m-z_c)+\log\sum_j e^{z_j-m}.
$$

This avoids taking a logarithm of a probability that might round to zero. The calculation costs $O(K)$ per row. Apply the maximum **separately to each row** of a batch. A masked attention row with no allowed keys has no probability distribution. Decide how to handle it before computing the maximum.

For $(1000,1000+\log 2,1000)$ the shifted weights are $(1/2,1,1/2)$. The probabilities are $(1/4,1/2,1/4)$. If the last class is correct, the loss is $\log 4$ and the logit gradient is $(1/4,1/2,-3/4)$. Its entries sum to zero because a common shift leaves the loss unchanged. Use this invariant in [softmax regression](../../03_supervised_learning/notes/06_softmax_regression.md).

## Cancellation in a variance calculation

For observations $10^9-1,10^9,10^9+1$, the population variance is $2/3$. The formula $\mathbb E[X^2]-(\mathbb E[X])^2$ subtracts two quantities near $10^{18}$. In typical double precision the small difference can disappear. If the data fit in memory, subtract the mean before squaring. For a stream, keep the count $n$, running mean $m_n$ and centered sum of squares $S_n$.

When a new observation $x$ arrives, let $\delta=x-m_n$. Then

$$
m_{n+1}=m_n+\frac{\delta}{n+1},\qquad
S_{n+1}=S_n+\delta(x-m_{n+1}).
$$

To derive the second update, expand the first $n$ deviations about $m_{n+1}$. Their cross term vanishes, leaving $S_n+n\delta^2/(n+1)^2$. The new observation contributes $n^2\delta^2/(n+1)^2$. Together the increment is $n\delta^2/(n+1)=\delta(x-m_{n+1})$. Initialize with $m_1=x_1,S_1=0$. Divide by $n$ for the population of observed rows or by $n-1$ for the usual sample variance when $n>1$.

## When a gradient check fails

For smooth $f$ and a fixed direction $v$, let $g(t)=f(w+tv)$. Taylor expansion at zero cancels the constant and quadratic terms in $g(h)-g(-h)$. A bounded third derivative near zero gives

$$
\frac{g(h)-g(-h)}{2h}=g'(0)+O(h^2),\qquad g'(0)=\nabla f(w)^\top v.
$$

If each loss evaluation has absolute error at most $\epsilon$, dividing their difference by $2h$ can add up to $\epsilon/h$ error. For positive $C,\epsilon$ and $h>0$, the derivative of $Ch^2+\epsilon/h$ is $2Ch-\epsilon/h^2$. Its sign changes from negative to positive at $h=(\epsilon/(2C))^{1/3}$, the minimizer of this bound. Sweep several step sizes because the constants vary. Fix random draws, use the same loss reduction on both sides, and avoid points where the derivative does not exist. A near-zero gradient needs an absolute tolerance as well as a relative one.

## Independent practice

1. For logits $(0,-1000)$ and a correct second class, compare the direct loss with a probability followed by a logarithm. Which intermediate value fails?
2. Find two matrices with the same condition number but different maximum singular values. How does that affect the largest stable step for half-sum least squares?
3. Compare the streaming update in two row orders with a centered two-pass calculation. Identify which differences are due to rounding and which are due to the denominator.
