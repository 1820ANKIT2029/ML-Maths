# 02.00 · Reading and testing a mathematical claim

[Module 02](../README.md) · [Notebook](../notebooks/00_proofs.ipynb) · [Revision](../REVISION.md)

**What exactly does a small gradient tell us?** A training curve can suggest a claim. A proof tells us which assumptions make the claim true. A counterexample shows where to stop trusting it.

## Start with a precise statement

Let $y_1,\ldots,y_n$ be real numbers, $n\ge1$. Among **constant** predictions $c\in\mathbb R$, the unique minimizer of the sum of squared errors $S(c)=\sum_i(y_i-c)^2$ is the sample mean $\bar y=\sum_i y_i/n$.

- **For every** dataset of this kind, the claim must hold. One valid counterexample would refute it.
- **Existence** means some value actually attains the minimum. For example, $e^{-c}$ on the real line approaches zero but never attains it.
- **Uniqueness** means equality at the minimum forces the same value of $c$. Uniqueness of predictions need not imply uniqueness of weights.

## Direct proof by expanding a square

Write $y_i-c=(y_i-\bar y)+(\bar y-c)$. Then

$$
\begin{aligned}
S(c)&=\sum_i(y_i-\bar y)^2
 +2(\bar y-c)\sum_i(y_i-\bar y)+\sum_i(\bar y-c)^2\\
&=S(\bar y)+n(c-\bar y)^2.
\end{aligned}
$$

The middle term vanishes because $\sum_i(y_i-\bar y)=\sum_i y_i-n\bar y=0$. The last term is nonnegative, and since $n>0$ it vanishes exactly when $c=\bar y$. This proves existence and uniqueness.

**Check.** For $y=(2,3,7)$, the mean is 4 and $S(4)=14$. At $c=6$, the increase must be $3(6-4)^2=12$. Direct calculation gives $16+9+1=26$. Changing from a sum to a mean rescales the gap to 4.

### Change an assumption

Replace the sample by a random variable $Y$ with finite second moment. Linearity of expectation gives $\mathbb E[Y-\mu]=0$ for $\mu=\mathbb E[Y]$. Exactly the same expansion yields

$$
\mathbb E[(Y-c)^2]=\operatorname{Var}(Y)+(c-\mu)^2.
$$

At each input $x$ where the conditional second moment exists, use the conditional distribution of $Y$ given $X=x$. This gives the conditional mean as the squared-loss target. A restricted family such as straight lines may be unable to represent it.

## Necessary and sufficient conditions

For differentiable $f$ at an interior minimum $c$, both small positive and small negative moves must have nonnegative loss change. Dividing by the signed step gives a nonnegative right derivative and a nonpositive left derivative. They coincide, hence $f'(c)=0$. Stationarity is **necessary** under these assumptions.

| Proposed converse or extension | Test | What fails |
|---|---|---|
| Every stationary point minimizes the function. | $f(c)=-c^2$ at zero | The point is a maximum. |
| Every constrained minimum has zero derivative. | $f(c)=c$ on $[0,1]$ at zero | Negative steps are infeasible. |
| Every minimum has a derivative. | $f(c)=\lvert c\rvert$ at zero | The left and right slopes disagree. |

For a differentiable convex function on the real line, the supporting inequality $f(t)\ge f(c)+f'(c)(t-c)$ makes stationarity **sufficient**. Substitute $f'(c)=0$ and the value at every $t$ is at least $f(c)$. [Optimization](05_optimization.md) develops the corresponding argument for constraints and corners.

## Induction turns a step into a guarantee

For the half-mean squared loss $S(c)/(2n)$ the derivative is $c-\bar y$. A constant learning rate $\eta$ gives $c_{t+1}=c_t-\eta(c_t-\bar y)$. Subtract $\bar y$ and write $e_t=c_t-\bar y$.

**Claim.** For every integer $t\ge0$, $e_t=(1-\eta)^t e_0$.

1. At $t=0$ the multiplier is one.
2. If the formula holds at $t$, then $e_{t+1}=(1-\eta)e_t=(1-\eta)^{t+1}e_0$.

For a nonzero initial error, convergence to zero is equivalent to $|1-\eta|<1$, or $0<\eta<2$. At $\eta=2$ the error keeps the same size and alternates sign. If $e_0=0$, every step stays at the optimum.

## Try without the solution

1. Replace the squared loss by absolute error on $(2,3,7)$. Disprove the claim that the mean still minimizes the objective. Show why moving away from the median increases it.
2. Give each row a nonnegative weight with positive total. Derive a weighted version of the square identity and state when uniqueness fails.
3. Use the half-**sum** squared loss instead of the half-mean. Find the new convergence interval and explain why duplicating the dataset changes it.

Continue to [linear algebra](01_linear_algebra.md) to see why an orthogonal residual plays the role of the zero sum in this proof.
