# 11.2d · SWAG · Stochastic Weight Averaging Gaussian

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/11_swag.md) · [Lecture](../lectures/11_swag.md) · [Notebook](../notebooks/11_swag.ipynb)

**Syllabus coverage.** SWAG

## 1. Can one optimization run supply several plausible sets of weights?

SWAG fits a Gaussian to weights visited late in stochastic gradient descent. Its diagonal term records coordinatewise variability. A small collection of deviation vectors captures directions along which several weights move together.

![SWAG · Stochastic Weight Averaging Gaussian · Late weights can move together along a shallow direction. Independent coordinate noise cannot preserve that direction of motion.](../diagrams/11_swag.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $w_t$ | P-vector of weights at snapshot t |
| $T$ | snapshot count |
| $\bar w_t$ | running weight mean |
| $v$ | diagonal variance vector |
| $D$ | P by K matrix of recent deviations |
| $z_1,z_2$ | independent standard normal vectors of sizes P and K |

$$
\bar w_t=\bar w_{t-1}+(w_t-\bar w_{t-1})/t,\quad v=T^{-1}\sum_t(w_t\odot w_t)-\bar w_T\odot\bar w_T\tag{1}
$$

Collect snapshots after reaching a useful region of the loss surface. Save recent columns $w_t-\bar w_t$ in D using the running mean at collection. Clip tiny negative estimates of v from rounding to zero. The full SWAG approximation combines two covariance estimates.

$$
w^*=\bar w_T+\frac{\sqrt v\odot z_1}{\sqrt2}+\frac{Dz_2}{\sqrt{2(K-1)}},\qquad \Sigma=\tfrac12\left[\operatorname{diag}(v)+DD^\top/(K-1)\right]\tag{2}
$$

Use $K>1$. Independence removes cross terms in the covariance. The half factors temper double counting of variance. For each sampled network refresh batch normalization statistics on training data when applicable and average predictions. The mean alone is the stochastic weight averaging predictor.

## 3. A worked example

Multiply **Deviation columns** by **Transpose**. Predict the shape of **Scatter** and compute its top-left entry.

![Deviation columns times Transpose gives Scatter](../diagrams/matrix/11_swag.svg)

$$
\begin{bmatrix}1&-1\\2&-2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&2\\-1&-2\end{bmatrix}=\begin{bmatrix}2&4\\4&8\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (-1)(-1)=2$. The scatter matrix has rows (2,4) and (4,8). Its determinant is zero and the direction (1,2) contains all of its variation. The diagonal component can restore variation off this line.

### How much variance is retained off the main direction?

Use the displayed D with two columns and diagonal variance (1,1). A unit vector perpendicular to (1,2) is $u=(2,-1)^\top/\sqrt5$.

$$
u^\top DD^\top u=\|D^\top u\|^2=0,\qquad u^\top\Sigma u=1/2\tag{4}
$$

All variance in that perpendicular direction comes from the diagonal term. Without it, samples would lie on a line.

## 4. Is a network evaluated at average weights the same as averaging predictions?

For nonlinear networks these generally differ. The former uses one point and the latter integrates predictions over weight draws.

### Why avoid snapshots from the initial descent?

Those weights can reflect rapid movement toward a good fit. Their scatter measures transient optimization drift along with local uncertainty.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Retained rank K | correlated directions | covariance misses structure | high memory use |

**Strength.** Obtains multiple parameter samples from one training trajectory.

**Assumptions and limitations.** A drifting or collapsed trajectory can give a poor Gaussian fit. Snapshot scatter depends on the learning rate.

**Time and space.** Moment updates cost $O(P)$ per snapshot. Storage and sampling cost $O(PK)$ instead of dense $O(P^2)$ covariance storage.

## 6. Experiment

Use the worked low-rank factor to draw synthetic weights. Check the empirical covariance against the exact diagonal-plus-low-rank formula.

<details>
<summary>Worked solution</summary>

The covariance should have a nonzero off-diagonal entry. Pure diagonal sampling removes it.

</details>

## 7. Problem set

1. Is a network evaluated at average weights the same as averaging predictions?
2. Why avoid snapshots from the initial descent?
3. Use the worked low-rank factor to draw synthetic weights. Check the empirical covariance against the exact diagonal-plus-low-rank formula.

[Open the problem set](../notebooks/11_swag.ipynb) · [Bayesian Neural Networks](../notes/08_bayesian_neural_networks.md) · [Deep Ensembles](../notes/10_deep_ensembles.md) · [Last-Layer Laplace](../notes/12_last_layer_laplace.md)

Further reading · [SWAG](https://arxiv.org/abs/1902.02476)
