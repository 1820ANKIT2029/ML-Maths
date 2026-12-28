# 11.1d · Expectation Propagation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_expectation_propagation.md) · [Lecture](../lectures/04_expectation_propagation.md) · [Notebook](../notebooks/04_expectation_propagation.ipynb)

**Syllabus coverage.** Expectation Propagation (EP)

## 1. Can a difficult likelihood be approximated one observation at a time?

Expectation propagation (EP) replaces difficult factors by tractable sites. To refine a site, remove its old contribution, insert the true factor temporarily and match the moments of that local distribution. This is useful for Gaussian models with non-Gaussian observations.

![Expectation Propagation · The cavity already contains all other sites. Removing the old site first prevents double counting. The new approximation matches the tilted mean and variance.](../diagrams/04_expectation_propagation.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $p_0$ | Gaussian prior |
| $f_i,\tilde f_i$ | true factor and approximate site |
| $q$ | global Gaussian approximation |
| $q_{\setminus i}$ | cavity without site i |
| $\Lambda,h$ | precision and precision times mean |
| $\eta$ | damping fraction |

$$
q\propto p_0\prod_i\tilde f_i,\qquad q_{\setminus i}\propto q/\tilde f_i,\qquad \hat p_i=\frac{f_iq_{\setminus i}}{\int f_i(z)q_{\setminus i}(z)\,dz}\tag{1}
$$

The cavity removes the previous approximation to factor $i$. Multiplying by the true factor gives the tilted distribution, provided its normalizing integral is finite and positive. We now need to put this distribution back into the Gaussian family.

### Why does the forward KL projection match moments?

Hold $\hat p_i$ fixed. Let its mean be $m$ and its covariance be $S$. Assume finite second moments, finite differential entropy and $S\succ0$. Write the proposed approximation as $q_{\rm new}=\mathcal N(\mu,K^{-1})$ with symmetric positive definite precision $K$.

In $\mathrm{KL}(\hat p_i\|q_{\rm new})$, the expected log density of $\hat p_i$ is constant in $\mu,K$. The terms left to minimize are

$$
F(\mu,K)=-\tfrac12\log\det K+
\tfrac12\mathbb E_{\hat p_i}[(z-\mu)^\top K(z-\mu)].
$$

Expand $z-\mu=(z-m)+(m-\mu)$. The cross term has zero expectation because $\mathbb E[z-m]=0$. The centered term is $\operatorname{tr}(K\mathbb E[(z-m)(z-m)^\top])=\operatorname{tr}(KS)$. Thus

$$
F(\mu,K)=-\tfrac12\log\det K+\tfrac12\operatorname{tr}(KS)
+\tfrac12(\mu-m)^\top K(\mu-m).
$$

For every admissible $K$, $\nabla_\mu F=K(\mu-m)$. The last term is uniquely minimized at $\mu=m$. For a symmetric perturbation $D$, factor $\det(K+tD)=\det K\det(I+tK^{-1}D)$. The coefficient of $t$ in the second determinant is $\operatorname{tr}(K^{-1}D)$. Differentiating at zero gives

$$
\left.\frac{d}{dt}F(m,K+tD)\right|_{t=0}
=\tfrac12\operatorname{tr}[(S-K^{-1})D].
$$

For this to vanish in every symmetric direction, $K^{-1}=S$. This stationary point is unique. Differentiating $(K+tD)(K+tD)^{-1}=I$ gives the inverse derivative $-K^{-1}DK^{-1}$ at zero, so the second derivative of $F$ along $D$ is $\tfrac12\|K^{-1/2}DK^{-1/2}\|_F^2>0$ for $D\ne0$. This proves uniqueness of the local projection. Convergence of the entire sequence of EP updates is a separate issue.

### Turn the projected distribution into a site

The Gaussian log density has quadratic and linear terms $-z^\top\Lambda z/2+h^\top z$, where $h=\Lambda\mu$. Dividing the matched Gaussian by the cavity subtracts the cavity's natural parameters. Damping interpolates the old site and this proposed site with $0<\eta\le1$.

$$
\Lambda_i^*=S^{-1}-\Lambda_{\setminus i},\quad h_i^*=S^{-1}m-h_{\setminus i},\qquad (\Lambda_i,h_i)\leftarrow(1-\eta)(\Lambda_i,h_i)+\eta(\Lambda_i^*,h_i^*)\tag{2}
$$

Cycle through sites, rebuilding the global approximation from the updated natural parameters. Check that the cavity and global precision remain positive definite. Individual sites can be unnormalized. If moments oscillate, reduce $\eta$ to give each proposed update less weight.

## 3. A worked example

The global mean has two positive coordinates. Can removing a single site make one of them negative? First convert to the natural vector so we can remove the site's contribution.

![Global precision times Global mean gives Natural vector](../diagrams/matrix/04_expectation_propagation.svg)

$$
\begin{bmatrix}3&1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\end{bmatrix}=\begin{bmatrix}5\\5\end{bmatrix}\tag{3}
$$

Remove a site with identity precision and $h_i=(1,0)^\top$. The cavity mean $u$ solves

$$
\begin{bmatrix}2&1\\1&1\end{bmatrix}u=\begin{bmatrix}4\\5\end{bmatrix}.
$$

Subtract the second equation from the first to get $u_1=-1$, then $u_2=6$. The off-diagonal precision couples the coordinates. Simply subtracting the two means would miss this effect.

### How does one threshold observation change a standard normal?

Use $f(z)=\mathbf1[z>0]$. The cavity is standard normal with density $\phi$, so normalization divides by one half. Since $\phi'(z)=-z\phi(z)$, the first moment is $2\int_0^\infty z\phi(z)\,dz=2\phi(0)$. Symmetry preserves the second raw moment of one.

$$
E[z\mid z>0]=\sqrt{2/\pi},\qquad \operatorname{Var}(z\mid z>0)=1-2/\pi\tag{4}
$$

The matched Gaussian has mean about 0.798 and variance 0.363. It still assigns some probability below zero, illustrating the limits of matching only two moments.

## 4. Is the tilted distribution the true full posterior?

The tilted density is exact when the product of the remaining sites is proportional to the product of the remaining true factors wherever $p_0f_i$ is positive. Matching each remaining factor separately suffices. Usually several of those sites are still approximate.

### How does EP differ from mean-field variational inference?

EP locally matches moments using a tilted-to-approximation divergence. Mean-field VI minimizes the opposite orientation globally within a product family. For the threshold example, any Gaussian with positive variance assigns positive mass to $z<0$, where the tilted density vanishes. The reverse KL from that Gaussian to the tilted distribution is infinite.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Damping fraction | new-site contribution | slow convergence | unstable oscillations |

**Strength.** Moment matching can represent broader marginals than a factorized fit.

**Assumptions and limitations.** Tilted moments must exist and may require quadrature. General convergence is not guaranteed.

**Time and space.** A dense d-dimensional refactorization costs $O(d^3)$ time and $O(d^2)$ space. Rank-one site changes can cost $O(d^2)$.

## 6. Experiment

Compute tilted moments by quadrature for the event $z>0$. Recover the fitted Gaussian by updating a single site's natural parameters.

<details>
<summary>Worked solution</summary>

Check the analytic half-normal moments and observe the fitted Gaussian's negative tail.

</details>

## 7. Problem set

1. Replace the hard threshold by a factor that equals $1$ above zero and $1/4$ elsewhere. Find the new normalizer, mean and variance. Does the reverse KL remain infinite?
2. Suppose a scalar cavity has variance $1$ and the tilted distribution has variance $2$. Find the proposed site precision. Identify which Gaussian must remain normalizable when this site is inserted.
3. Change the event in the notebook to $z>1$. Derive the first two raw moments using integration by parts, then check the quadrature and the mass the projection places below the new threshold.

[Open the problem set](../notebooks/04_expectation_propagation.ipynb) · [Variational Inference · ELBO, Mean Field and Structure](../notes/03_variational_inference.md) · [Laplace Approximation](../notes/07_laplace.md) · [Gaussian Process Classification](../notes/16_gp_classification.md)

Further reading · [EP](https://arxiv.org/abs/1301.2294) · [GPML](https://gaussianprocess.org/gpml/chapters/)
