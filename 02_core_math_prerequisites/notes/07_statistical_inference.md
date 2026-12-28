# 02.07 · Statistical inference

[Module 02](../README.md) · [Notebook](../notebooks/07_statistical_inference.ipynb) · [Revision](../REVISION.md)

**Three of four alerts were followed by delays. How certain should we be about the fifth?** A point estimate, a posterior distribution and a confidence interval answer different questions about the same four observations.

## 1. Specify the sampling model

Let $Y_i=1$ when the $i$th flagged delivery is late. Given a fixed parameter $p\in[0,1]$, assume the $n\ge1$ indicators are independent Bernoulli draws with the same late probability. Write $K=\sum_iY_i$ for the random count and $k$ for the realized count.

The target $p$ is the probability of a delay **among flagged deliveries**. Sampling only alerts gives no direct estimate of delays missed by the detector. Shared storms or repeated routes can make alerts dependent. A change in operating conditions can change $p$.

## 2. Maximum likelihood

For a specific sequence of outcomes, independence makes its likelihood a product. Grouping the factors for ones and zeros gives

$$
L(p)=\prod_{i=1}^n p^{y_i}(1-p)^{1-y_i}=p^k(1-p)^{n-k}.
$$

For the count alone, multiply by $\binom nk$ to include all orderings. The factor is constant in $p$, so either version yields the same **maximum likelihood estimate** (MLE).

For $0<k<n$, take the natural logarithm and differentiate on the open interval $(0,1)$.

$$
\begin{aligned}
\ell(p)&=k\log p+(n-k)\log(1-p),\\
\ell'(p)&=\frac{k}{p}-\frac{n-k}{1-p}
=\frac{k-np}{p(1-p)},\\
\ell''(p)&=-\frac{k}{p^2}-\frac{n-k}{(1-p)^2}<0.
\end{aligned}
$$

The sign of $\ell'(p)$ changes from positive to negative at $k/n$. With all failures the maximum is at zero. With all successes it is at one. For $k=3,n=4$, $\hat p=3/4$. A boundary MLE can incur infinite log loss on the first contrary observation.

## 3. Prior information, MAP and prediction

A beta prior with $\alpha,\beta>0$ has density proportional to $p^{\alpha-1}(1-p)^{\beta-1}$. Bayes' rule multiplies that density by the likelihood. Combining exponents gives

$$
p\mid y_{1:n}\sim\operatorname{Beta}(a,b),\qquad
a=\alpha+k,\quad b=\beta+n-k.
$$

For $a,b>1$, the log posterior has the same derivative as the log likelihood with $k$ replaced by $a-1$ and $n-k$ by $b-1$. Its mode, the **maximum a posteriori** (MAP) estimate, is $(a-1)/(a+b-2)$. Outside this interior case, check the density at its boundaries before using a mode formula.

The **posterior predictive probability** averages the conditional chance of a delay over the unknown parameter. Conditional on $p$, assume the next trial follows the same model. With $B(a,b)=\int_0^1 u^{a-1}(1-u)^{b-1}\,du$,

$$
P(Y_{n+1}=1\mid y_{1:n})
=\int_0^1 u\,\frac{u^{a-1}(1-u)^{b-1}}{B(a,b)}\,du
=\frac{B(a+1,b)}{B(a,b)}=\frac{a}{a+b}.
$$

For the last equality, split $1=u+(1-u)$ inside $B(a,b)$ to obtain $B(a,b)=B(a+1,b)+B(a,b+1)$. Integrating the derivative of $u^a(1-u)^b$ from zero to one gives $aB(a,b+1)=bB(a+1,b)$. Combining the identities gives the ratio.

For our four observations and a $\operatorname{Beta}(2,2)$ prior, the posterior is $\operatorname{Beta}(5,3)$.

| Quantity | Calculation | What it answers |
|---|---:|---|
| MLE | $3/4=0.75$ | Which parameter maximizes the likelihood? |
| MAP | $4/6\approx0.667$ | Where does the posterior density over $p$ peak? |
| Posterior mean | $5/8=0.625$ | What probability does this model give the next delay? |

The posterior mean is a weighted average of the observed proportion and the prior mean, with weights $n/(n+\alpha+\beta)$ and $(\alpha+\beta)/(n+\alpha+\beta)$. The prior has more influence in smaller samples.

## 4. Compare estimators over repeated samples

Now hold the true $p$ fixed and repeatedly draw $n$ observations. An **estimator** $T$ is a function of the random data. Its bias is $\mathbb E_p[T]-p$. Expanding the square around its mean makes the cross term vanish.

$$
\mathbb E_p[(T-p)^2]
=\mathbb E_p[(T-\mathbb E_pT)^2]+(\mathbb E_pT-p)^2
=\operatorname{Var}_p(T)+\operatorname{Bias}_p(T)^2.
$$

From [Bernoulli moments](06_probability.md), $\mathbb E_p[K]=np$ and independence gives $\operatorname{Var}_p(K)=np(1-p)$. For $T=(K+c)/d$ with fixed $d>0$,

$$
\operatorname{Bias}_p(T)=\frac{np+c}{d}-p,\qquad
\operatorname{Var}_p(T)=\frac{np(1-p)}{d^2}.
$$

At $n=4$, the MLE has mean squared error $p(1-p)/4$. The MAP above uses $c=1,d=6$, so its mean squared error is $[4p(1-p)+(1-2p)^2]/36=1/36$. At $p=0.5$ the MAP wins over $1/16$. At $p=0.9$ the MLE wins with $0.0225$. These comparisons assume the given true rates for analysis. Four outcomes cannot tell us the true rate exactly.

## 5. How wide is a confidence interval?

A frequentist interval is a rule that maps a sample to a range of plausible parameter values. Its **coverage** at fixed $p$ is the probability, over repeated samples, that the range contains $p$.

For a candidate rate $p$, the sampling variance of the sample proportion is $p(1-p)/n$. A normal approximation suggests retaining candidates satisfying

$$
(\hat p-p)^2\le z^2p(1-p)/n,
\qquad z=\Phi^{-1}(0.975)\approx1.96.
$$

Expand to get $(n+z^2)p^2-(2n\hat p+z^2)p+n\hat p^2\le0$. Since the squared coefficient is positive, take all $p$ between the roots. The quadratic formula gives the **Wilson score interval** with center $c$ and half-width $w$.

$$
c=\frac{\hat p+z^2/(2n)}{1+z^2/n},
\qquad
w=\frac{z}{1+z^2/n}
\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}.
$$

The standardized score uses $0<p<1$. At $p=0$ the count is deterministically zero and at $p=1$ it is deterministically $n$. The polynomial inequality includes these candidates exactly when the observed count agrees. Substituting $\hat p=0$ gives $[0,z^2/(n+z^2)]$. Substituting $\hat p=1$ gives $[n/(n+z^2),1]$.

For $3/4$ this gives approximately $[0.301,0.954]$. A nominal 95% target need not give exactly 95% coverage, especially with four trials. The notebook checks coverage by enumerating all possible counts. A Bayesian 95% credible interval instead contains 95% of the posterior probability under the chosen model and prior.

## Independent practice

1. A small depot reports four delays out of four alerts. Compute all three point estimates and the Wilson bounds. Which estimate is most vulnerable to a single future on-time outcome under log loss?
2. Derive the true rates at which the MLE and MAP have equal mean squared errors for $n=4$.
3. In a new experiment, two independent storms each produce a pair of alerts with identical outcomes within each pair. For the same marginal delay probability, how does this change the variance of the sample proportion relative to four independent trials?

Continue to [conjugate priors](../../11_probabilistic_bayesian_ml/notes/01_conjugacy.md), [bias and variance](../../12_ml_pipeline_concepts/notes/46_bias_variance.md) or [group splits](../../12_ml_pipeline_concepts/notes/28_group_splits.md).
