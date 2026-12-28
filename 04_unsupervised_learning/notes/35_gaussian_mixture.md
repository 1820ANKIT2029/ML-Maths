# 04.4.c · Gaussian Mixture Density

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/35_gaussian_mixture.ipynb) · [Next lecture in the core sequence](55_em.md)

## 1. What should a journey halfway between two traffic regimes tell us?

Suppose a delivery time is drawn from either a quiet-road population or a congested-road population. We observe the duration, but the traffic log has gone missing. Assigning a borderline trip to one population throws away evidence about the other. We will keep both possibilities and ask how strongly the observed time supports each.

A Gaussian mixture adds several bell-shaped densities with learned weights.

```text
component 1   0.25 x 0.6 --+
                           +-- density 0.30
component 2   0.75 x 0.2 --+   posterior 50/50
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $K,\pi_j$ | Component count and mixing weights summing to one |
| $\mu_j,\Sigma_j$ | Mean and covariance of component $j$ |
| $F$ | Density matrix $F_{ij}=\mathcal N(x_i;\mu_j,\Sigma_j)$ |
| $R$ | Responsibilities $n\times K$ |

$$
p(x)=\sum_j\pi_j\mathcal N(x;\mu_j,\Sigma_j)\qquad\tag{1}
$$

A mixture first draws a component index using the probabilities $\pi_j$ and then draws a Gaussian observation from that component. Multiplication by $F$ sums over the unknown index. The logarithm in $\ell$ acts on those sums, not on each separate component.

$$
\max\ \ell=\mathbf1_n^\top\log(F\pi)\qquad\tag{2}
$$

Bayes' rule gives $R=\operatorname{diag}(F\pi)^{-1}F\operatorname{diag}(\pi)$. With $s=R^\top\mathbf1_n$, the weighted likelihood gives $\pi_j=s_j/n$ and the mean rows $\operatorname{diag}(s)^{-1}R^\top X$. Average centered outer products with weights $R_{ij}/s_j$ to update each covariance. Add a small variance floor against collapse.

## 3. From hidden indicators to weighted estimates

Introduce a hidden indicator $z_{ij}$ equal to one when trip $i$ came from component $j$. If we could read the traffic log, the joint log likelihood would be a sum of the following terms, where $u_{ij}=x_i-\mu_j$.

$$
\sum_{i,j}z_{ij}\left[\log\pi_j-\frac d2\log(2\pi)-\frac12\log\det\Sigma_j-\frac12u_{ij}^\top\Sigma_j^{-1}u_{ij}\right].\qquad\tag{3}
$$

With missing indicators take their conditional means under the current parameters. The only random factor in each term is $z_{ij}$, whose expectation is $R_{ij}$. Holding these weights fixed replaces a difficult logarithm of a sum with a weighted sum of logarithms. The next lecture on EM justifies this substitution.

For the mean, differentiate the weighted expression. For the covariance, collect the outer products into $B_j=\sum_i R_{ij}u_{ij}u_{ij}^\top$ using the updated mean. For precision $P_j=\Sigma_j^{-1}$ the covariance-dependent part is $(s_j\log\det P_j-\operatorname{tr}(P_j B_j))/2$. Using $d\log\det P_j=\operatorname{tr}(P_j^{-1}dP_j)$ gives the second of the two stationarity conditions

$$
\sum_i R_{ij}P_j(x_i-\mu_j)=0,\qquad \tfrac12(s_jP_j^{-1}-B_j)=0.\qquad\tag{4}
$$

For $s_j>0$ the weighted mean $\mu_j=\sum_iR_{ij}x_i/s_j$ maximizes the concave quadratic for every positive definite precision. When $B_j$ is positive definite, strict concavity in precision gives the unique update $\Sigma_j=B_j/s_j$. A singular scatter permits precision to diverge along a null direction. A zero-weight component has no identified mean or covariance. For the mixing proportions introduce a multiplier $\lambda$ for $\sum_j\pi_j=1$. The derivative gives $s_j/\pi_j=\lambda$. Summing the implied weights yields $\lambda=\sum_js_j=n$.

There is a subtle failure here. One component can center on one observation while its variance shrinks toward zero. Its density there diverges. If the other components keep positive density elsewhere, the overall likelihood is unbounded. A covariance floor changes the fitting problem in a useful, explicit way.

For fixed positive weights and centers with common covariance $\sigma^2 I$, let $a$ be a nearest center to $x_i$. Common Gaussian factors and the posterior denominator cancel, giving

$$
\log\frac{R_{ij}}{R_{ia}}=\log\frac{\pi_j}{\pi_a}
-\frac{\|x_i-\mu_j\|^2-\|x_i-\mu_a\|^2}{2\sigma^2}.
$$

For any farther center this tends to $-\infty$. If $a$ is uniquely nearest, $R_{ia}=1/(1+\sum_{j\ne a}R_{ij}/R_{ia})\to1$. Tied nearest centers instead split the limiting mass in proportion to their weights.

## 4. A worked example

![Densities F multiplied by Mixing weights gives Mixture density.](../diagrams/35_gaussian_mixture.svg)

Find entry $(2,1)$ of **Mixture density**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}3/5&1/5\\1/10&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1/4\\3/4\end{bmatrix}=\begin{bmatrix}3/10\\2/5\end{bmatrix}\qquad\tag{5}
$$

The first query has density 0.30. Each component contributes 0.15, so both posterior memberships are 0.5 despite unequal prior weights. The second query has density 0.40.

## 5. Algorithm and assumptions

1. Initialize means and covariances.
2. Compute component probabilities for every row.
3. Refit using fractional membership until stable.

**When to use it.** Continuous tables with several elliptical populations. Each component has enough effective observations for its covariance.

**A point to watch.** The highest density component can lose after weighting by its prior.

## 6. Experimental design

**Preprocessing Required:** Use common measurement units and finite inputs. A density changes with units, so compare models on the same scale.

**Evaluation design:** Fit each candidate density on training folds. Compare $\frac1m\sum_{i=1}^m\log p(x_i)$ on $m$ excluded rows. Larger values mean more predictive probability density.

**Sanity Check:** Compare held-out log likelihood and minimum covariance eigenvalues.

**Question for the experiment.** For each candidate component count, examine held-out likelihood. Does one additional fitted component establish that a third traffic regime exists?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Components | Number of Gaussian terms | Merges populations | Singular tiny groups |
| Variance floor | Minimum spread | Collapse | Excess smoothing |

**Strengths (Pros):**

- Soft assignments
- Evaluable likelihood

**Weaknesses (Cons):**

- Local optima
- Covariance instability

**Time & Space Complexity:** One full-covariance round costs $O(nKd^2+Kd^3)$ time and $O(nK+Kd^2)$ space. Cached factors give $O(Kd^2)$ query time.

</details>

## 7. Problems

1. Why can equal responsibilities occur with unequal weights?
2. Assume equal spherical covariance $\sigma^2 I$ and positive mixing proportions. Show that a uniquely closest center receives probability approaching one as $\sigma^2$ tends to zero.
3. Take the log ratio of two Gaussian responsibilities. Check the small-variance limit for a point near one center and a second point exactly halfway between them.

<details>
<summary>Solution to problem 1</summary>

The products $\pi_jF_{ij}$ can match when the lower-weight component has proportionally greater density.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/35_gaussian_mixture.ipynb) · [EM Algorithm](55_em.md) · [Kernel Density Estimation (KDE)](33_kde.md)

Further reading · [Stanford CS229 — Gaussian Mixture Density](https://cs229.stanford.edu/notes_archive/cs229-notes7b.pdf)
