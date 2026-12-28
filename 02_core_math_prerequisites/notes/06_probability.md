# 02.06 · Probability and random variables

[Module 02](../README.md) · [Notebook](../notebooks/06_probability.ipynb) · [Revision](../REVISION.md)

**A courier receives a delay alert. What should change in the forecast?** Start with a population we can count exactly. Then let the outcome be a continuous delivery time and see which parts of the calculation survive.

## 1. Build the joint distribution

Select one of the 100 trips below uniformly at random. Let $Y=1$ mean late and $F=1$ mean flagged. Each is an **indicator**, a random variable taking values zero and one. Lowercase $y,f$ denote their observed values.

| Outcome | $F=1$ | $F=0$ | Total |
|---|---:|---:|---:|
| $Y=1$ | 16 | 4 | 20 |
| $Y=0$ | 8 | 72 | 80 |
| Total | 24 | 76 | 100 |

Divide each interior count by 100 to obtain the **joint probability mass** $p(y,f)=P(Y=y,F=f)$. Its entries are nonnegative and sum to one. These probabilities are exact for the uniform draw from this table. Applying them to tomorrow's trips requires a sampling assumption.

- **Marginalize** by summing over the variable you do not observe. For example, $P(Y=1)=\sum_f p(1,f)=0.16+0.04=0.20$.
- **Condition** by restricting the population, then renormalizing. For $P(F=f)>0$, $P(Y=y\mid F=f)=p(y,f)/P(F=f)$.
- **Factorize** by rearranging that definition. Either ordering gives the same joint probability.

$$
p(y,f)=P(Y=y\mid F=f)P(F=f)=P(F=f\mid Y=y)P(Y=y).
$$

Summing the last expression over $y$ gives the denominator in Bayes' rule. In the table, the true alert rate among late trips is $16/20=0.8$ and the false alert rate is $8/80=0.1$.

$$
P(Y=1\mid F=1)=
\frac{0.8(0.2)}{0.8(0.2)+0.1(0.8)}
=\frac{16}{24}=\frac23.
$$

For unflagged trips the corresponding probability is $4/76=1/19$. A flag changes the estimated risk even though neither forecast is certain.

## 2. Expectation, variance and covariance

For a discrete random variable $X$, $\mathbb E[g(X)]=\sum_x g(x)P(X=x)$ whenever the absolute expectation is finite. For a **Bernoulli** variable with success probability $p$, the mean is $1p+0(1-p)=p$. Since $Y^2=Y$,

$$
\operatorname{Var}(Y)
=\mathbb E[(Y-\mathbb E Y)^2]
=\mathbb E[Y^2]-(\mathbb E Y)^2=p(1-p).
$$

At $p=0.2$ this variance is $0.16$. This is a population calculation over the table. The sample variance with divisor $n-1$ addresses a different question about estimating an unknown population variance.

**Independence** means $p(y,f)=P(Y=y)P(F=f)$ for every pair. Here $p(1,1)=0.16$ whereas $0.2(0.24)=0.048$. Expanding the centered product gives

$$
\operatorname{Cov}(Y,F)=\mathbb E[YF]-\mathbb E[Y]\mathbb E[F]
=0.16-0.048=0.112.
$$

With finite second moments, independence implies zero covariance because the double sum for $\mathbb E[YF]$ factorizes. The converse fails in general. For $X$ uniform on $\{-1,0,1\}$, set $Z=X^2$. Then $\mathbb E[X]=\mathbb E[X^3]=0$, hence $\operatorname{Cov}(X,Z)=0$. Knowing $X=0$ nevertheless determines $Z$.

## 3. Which prediction minimizes squared loss?

Write $m(f)=\mathbb E[Y\mid F=f]$. Because each conditional mean is an average within a group, weighting by the group probabilities gives the overall mean.

$$
\sum_f m(f)P(F=f)=\sum_f\sum_y y\,p(y,f)=\mathbb E[Y].
$$

Here $0.24(2/3)+0.76(1/19)=0.20$. To score any forecast $g(F)$, split the residual into two pieces.

$$
Y-g(F)=(Y-m(F))+(m(F)-g(F)).
$$

Given $F$, the second piece is a constant and the first has mean zero. Squaring and taking conditional expectations therefore removes the cross term.

$$
\mathbb E[(Y-g(F))^2\mid F]
=\operatorname{Var}(Y\mid F)+(m(F)-g(F))^2.
$$

The conditional mean minimizes expected squared loss over all functions of $F$. With the constant forecast $g(F)=\mathbb E[Y]$, averaging both sides yields the **law of total variance**.

$$
\operatorname{Var}(Y)
=\mathbb E[\operatorname{Var}(Y\mid F)]
+\operatorname{Var}(m(F)).
$$

| Quantity | Calculation | Result |
|---|---|---:|
| Remaining squared error using the flag | $0.24(2/3)(1/3)+0.76(1/19)(18/19)$ | 0.091228 |
| Reduction from using the flag | $0.24(2/3-0.2)^2+0.76(1/19-0.2)^2$ | 0.068772 |
| Original squared error | $0.2(0.8)$ | 0.160000 |

This decomposition describes the table exactly. A model estimated from a small training set may fail to achieve the same reduction on new trips.

## 4. From counts to continuous time

For a continuous quantity, integrate the **density** over an interval to obtain its probability. A Gaussian model $T\sim\mathcal N(\mu,\sigma^2)$ with $\sigma>0$ has density

$$
f_T(t)=\frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(t-\mu)^2}{2\sigma^2}\right).
$$

**Where does the constant come from?** Let $I=\int_{\mathbb R}e^{-u^2/2}\,du$. Square the integral and use polar coordinates in the plane. The integrand is nonnegative, and the area element is $r\,dr\,d\theta$.

$$
I^2=\int_{\mathbb R^2}e^{-(u^2+v^2)/2}\,du\,dv
=2\pi\int_0^\infty re^{-r^2/2}\,dr=2\pi.
$$

Thus the standard density $\phi(u)=e^{-u^2/2}/\sqrt{2\pi}$ integrates to one. Symmetry gives mean zero. Since $\phi'(u)=-u\phi(u)$, integration by parts gives $\int_{\mathbb R}u^2\phi(u)\,du=[-u\phi(u)]_{-\infty}^\infty+\int_{\mathbb R}\phi(u)\,du=1$. For $T=\mu+\sigma U$ with $U$ standard normal, the mean is $\mu$ and the variance is $\sigma^2$.

The density has units of inverse minutes for a duration in minutes. A single exact time has probability zero. Substitute $u=(t-\mu)/\sigma$ and $dt=\sigma\,du$ into the integral to get

$$
P(a<T\le b)=
\int_a^b f_T(t)\,dt
=\Phi\!\left(\frac{b-\mu}{\sigma}\right)-\Phi\!\left(\frac{a-\mu}{\sigma}\right),
$$

where $\Phi$ is the standard normal cumulative distribution function. At $\mu=20$ minutes and $\sigma=4$ minutes, $P(T>24)=1-\Phi(1)\approx0.158655$. A Gaussian also assigns some mass to negative durations. Check this tail and the right tail before using the model for deadlines.

The same conditional-mean proof applies to continuous targets with finite second moment. Gaussian noise is an extra modeling assumption, unnecessary for that proof.

## Independent practice

1. Keep the two alert rates fixed. Find the prevalence of lateness at which an alert is equally likely to be true or false.
2. Let missing a late trip cost eight units and sending an unnecessary warning cost two. Derive the decision threshold. Compute expected cost with and without access to the flag.
3. Construct a two-point distribution with the same mean and variance as the Gaussian example. Compare its probability of exceeding 24 minutes.

Continue to [statistical inference](07_statistical_inference.md), [Naive Bayes](../../03_supervised_learning/notes/13_naive_bayes.md) or [predictive uncertainty](../../11_probabilistic_bayesian_ml/notes/14_uncertainty.md).
