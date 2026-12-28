# 04.2.g · Factor Analysis

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/18_factor_analysis.ipynb) · [Next lecture in the core sequence](12_pca.md)

## 1. Can two noisy instruments reveal a common signal?

Suppose two instruments measure the same underlying vibration at different gains. One is precise and the other is noisy. A reading twice as large need not be twice as informative. We will separate the variation shared by the instruments from the error unique to each and use that distinction to estimate the vibration.

Factor analysis models correlations through hidden causes plus feature-specific noise.

```text
                hidden z
               /        \
noise e1 -> x1            x2 <- noise e2
          loading 2     loading 1
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $z$ | Latent $r$-vector distributed as $\mathcal N(0,I)$ |
| $W$ | Loadings $d\times r$ |
| $\Psi$ | Diagonal noise covariance |
| $C$ | Observed covariance $WW^\top+\Psi$ |
| $A$ | Centered data |

$$
x=\mu+Wz+\epsilon,\qquad\epsilon\sim\mathcal N(0,\Psi)\qquad\tag{1}
$$

The latent vector $z$ and independent error $\epsilon$ have mean zero. For features $a,b$ with $a\ne b$, $C_{ab}$ equals the dot product of two loading rows. Each diagonal $C_{aa}$ also includes that feature's private noise variance.

$$
L=\tfrac n2\log\det C+\tfrac12\operatorname{tr}(C^{-1}A^\top A)\qquad\tag{2}
$$

Independence makes cross covariances zero, so the signal covariance is $WIW^\top$. Summing Gaussian negative log densities gives $L$ up to constants. For a conditional update set $M=AW_C$ with $W_C=C^{-1}W$. Then $M$ contains posterior means. The expected sum of factor outer products is $T=M^\top M+n(I_r-W^\top C^{-1}W)$. Solve $W_{\rm new}T=A^\top M$, then use the diagonal of $(A^\top A-W_{\rm new}M^\top A)/n$ for the next noise covariance.

## 3. Conditioning on a noisy measurement

Let $u=x-\mu$. Combining the standard normal prior for $z$ and the conditional Gaussian for $u$ gives, up to a constant independent of $z$,

$$
-2\log p(z\mid x)=z^\top z+(u-Wz)^\top\Psi^{-1}(u-Wz)+\text{constant}.\qquad\tag{3}
$$

Expand the square. The coefficient of the quadratic term is $B=I_r+W^\top\Psi^{-1}W$ and the linear term is $-2z^\top W^\top\Psi^{-1}u$. Choose $m$ so that $Bm=W^\top\Psi^{-1}u$. Completing the square turns all terms involving $z$ into $(z-m)^\top B(z-m)$. Thus

$$
E[z\mid x]=m,\qquad \operatorname{Cov}(z\mid x)=B^{-1},\qquad E[zz^\top\mid x]=B^{-1}+mm^\top.\qquad\tag{4}
$$

Assume all diagonal noise variances are positive. The identity $BW^\top C^{-1}=W^\top\Psi^{-1}$ follows by expanding $B$ and using $C=WW^\top+\Psi$. Consequently $m=W^\top C^{-1}u$ and $B(I_r-W^\top C^{-1}W)=I_r$. This proves the equivalent covariance forms above.

For two independent noisy readings $u_1,u_2$ of the same factor, with unit loadings and noise variances 1 and 9, $B=1+1+1/9=19/9$. The posterior mean is $(9u_1+u_2)/19$ and variance $9/19$. The readings have a 9 to 1 weight ratio, with remaining weight on the prior mean of zero.

The second moment matters for EM. A regression on posterior means alone would treat an uncertain factor as if we had measured it exactly. To see the effect, consider just one centered reading $u=z+\epsilon$ with noise variance $\tau^2$. The conditional mean is $u/(1+\tau^2)$ and the conditional variance is $\tau^2/(1+\tau^2)$. As measurement noise grows, the observation tells us less, so the posterior returns to the prior.

For a whole dataset stack the $m_i^\top$ as rows of $M$. The sufficient statistic for the factor second moment is $M^\top M+nB^{-1}$. Differentiating expected reconstruction error with respect to the loadings gives $W_{\rm new}(M^\top M+nB^{-1})=A^\top M$. To see both parameter updates, put $T=M^\top M+nB^{-1}$ and test a loading matrix $V$. The expected residual scatter is $R=A^\top A-A^\top MV^\top-VM^\top A+VTV^\top$. The gradient of $\operatorname{tr}(\Psi^{-1}R)/2$ in $V$ is $\Psi^{-1}(VT-A^\top M)$. At its zero the last term of $R$ cancels $-A^\top MV^\top$. Each noise variance $s>0$ minimizes $(n\log s+R_{jj}/s)/2$ at $s=R_{jj}/n$ when the residual scatter is positive, since the derivative has sign $ns-R_{jj}$. For zero scatter a positive floor prevents variance collapse.

## 4. A worked example

![Loadings multiplied by Transpose gives Shared covariance.](../diagrams/18_factor_analysis.svg)

Find entry $(1,1)$ of **Shared covariance**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}2\\1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&1\end{bmatrix}=\begin{bmatrix}4&2\\2&1\end{bmatrix}\qquad\tag{5}
$$

Add noise diagonal $(1,3)$ to get covariance with rows $(5,2)$ and $(2,4)$. The off-diagonal value 2 comes entirely from the common factor.

## 5. Algorithm and assumptions

1. Choose a latent dimension.
2. Estimate loadings and diagonal noise by likelihood.
3. Infer conditional factor means.

**When to use it.** Continuous tables with latent factors and uneven measurement noise. Factors and independent errors have plausible Gaussian distributions.

**A point to watch.** A rotation of the factors can leave the observed distribution unchanged.

## 6. Experimental design

**Preprocessing Required:** Keep the original units when magnitudes already mean the same thing. Estimate any centering or scaling from training rows.

**Evaluation design:** For each fold, learn the representation on training rows and freeze it on validation rows. Compare pairwise distance distortion for projection, absolute source correlation for ICA, log likelihood for factor analysis and reconstruction error otherwise.

**Sanity Check:** Check held-out log likelihood and residual correlations.

**Question for the experiment.** Compare one, two and four factors on held-out data. If training fit improves while validation log likelihood falls, which additional parameters might be fitting noise?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Factors | Latent width | Residual correlations | Overfit |
| Iterations | Likelihood refinement | Unfinished fit | Extra work |

**Strengths (Pros):**

- Separate noise scales
- Probabilistic scores

**Weaknesses (Cons):**

- Rotation ambiguity
- Gaussian assumptions

**Time & Space Complexity:** Direct covariance evaluation uses $O(nd^2+d^3)$ time and $O(d^2)$ extra space. Low-rank solvers save work. Cached factor scores cost $O(dr)$ per input.

</details>

## 7. Problems

1. Why can multiple loading matrices explain the same covariance?
2. Derive the posterior by completing the square. For one latent coordinate and two observations of it with variances 1 and 9, find the relative weights of their readings.
3. Compute the conditional mean both in factor space and observation space. Verify that swapping the noisy and precise instruments changes the estimate even when their readings stay fixed.

<details>
<summary>Solution to problem 1</summary>

For an orthogonal matrix $R$, $(WR)(WR)^\top=WW^\top$. Rotation preserves the observable covariance.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/18_factor_analysis.ipynb) · [Principal Component Analysis (PCA)](12_pca.md) · [EM Algorithm](55_em.md)

Further reading · [Stanford CS229 — Factor Analysis](https://cs229.stanford.edu/notes_archive/cs229-notes9.pdf)
