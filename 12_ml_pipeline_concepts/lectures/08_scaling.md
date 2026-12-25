# 12.5a · Scaling and Normalization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/08_scaling.md) · [Lecture](../lectures/08_scaling.md) · [Notebook](../notebooks/08_scaling.ipynb)

**Syllabus coverage.** Scaling & Normalization (MinMax, Standard, Robust, MaxAbs, L1, L2, Log, Box-Cox, Yeo-Johnson, Power, Quantile)

## 1. Why can changing meters to centimeters change a prediction?

Distances and penalties depend on units. Column scaling changes how features compete. Row normalization changes whether a model sees total magnitude or only relative composition.

![Scaling and Normalization · Training mean two and scale one give the first line. A training range of zero to four gives the second.](../diagrams/08_scaling.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d inputs |
| $\mu,s$ | training means and positive scales |
| $D$ | diagonal scale matrix |
| $z_i$ | transformed column for example i |
| $p$ | norm order |

$$
D=\operatorname{diag}(s),\quad Z=(X-\mathbf1\mu^\top)D^{-1},\qquad \|z_i-z_j\|^2=(x_i-x_j)^\top D^{-2}(x_i-x_j)\tag{1}
$$

Centering cancels in differences. Dividing each coordinate by its training spread gives a diagonal distance metric. A constant feature needs an explicit unit fallback or removal. To discard magnitude instead, normalize each nonzero row.

$$
u_i=x_i/\|x_i\|_p,\qquad \|u_i-u_j\|_2^2=2-2u_i^\top u_j\quad(p=2)\tag{2}
$$

Expand squared distance and use unit lengths. Preserve zero rows separately. For sparse counts avoid centering if it would create a dense matrix.

## 3. A worked example

Multiply **Centered rows** by **Inverse scales**. Predict the shape of **Standardized rows** and compute its top-left entry.

![Centered rows times Inverse scales gives Standardized rows](../diagrams/matrix/08_scaling.svg)

$$
\begin{bmatrix}-2&10\\2&-10\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&0\\0&1/10\end{bmatrix}=\begin{bmatrix}-1&1\\1&-1\end{bmatrix}\tag{3}
$$

The first entry is $(-2)(1/2) + (10)(0)=-1$. Both coordinates now contribute equally to squared distance. Their combined squared distance is eight.

### What happens to ridge under rescaling?

Let z equal x divided by s. Preserving predictions requires a rescaled coefficient v.

$$
wx=vz,\quad v=sw,\quad \lambda v^2=\lambda s^2w^2\tag{4}
$$

A scale of ten multiplies the effective penalty on w by 100 at fixed lambda.

## 4. Must all test values fall in the unit interval after MinMax?

No. A new maximum exceeds one unless the transform explicitly clips it.

### When might normalization lose the target signal?

If the total number of purchases matters, normalizing the basket counts removes that total.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Robust quantile span | reference spread | unstable scale | tail influence |

**Strength.** Makes regularization comparable across physical units.

**Assumptions and limitations.** Training extrema do not bound future data.

**Time and space.** Column scaling costs $O(nd)$ work and $O(d)$ state. Exact sorted quantiles typically cost $O(dn\log n)$.

| Method or check | How to use it |
|---|---|
| **MinMax** | Subtract the minimum and divide by range. |
| **Standard** | Subtract the mean and divide by standard deviation. |
| **Robust** | Use median and interquartile range. |
| **MaxAbs** | Divide by the largest absolute value. |
| **L1** | Divide a row by total absolute magnitude. |
| **L2** | Divide by Euclidean length. |
| **Log** | Compress ratios of positive values. |
| **Box–Cox** | Fit a power to strictly positive inputs. |
| **Yeo–Johnson** | Use separate branches for signed values. |
| **Power** | Choose a family and estimate its shape within each fold. |
| **Quantile** | Map empirical ranks to a chosen reference distribution. |

## 6. Experiment

Compare scalers fitted on the same training column and transform an extreme test observation.

<details>
<summary>Worked solution</summary>

The held-out maximum should exceed one under unclipped MinMax.

</details>

## 7. Problem set

1. Must all test values fall in the unit interval after MinMax?
2. When might normalization lose the target signal?
3. Compare scalers fitted on the same training column and transform an extreme test observation.

[Open the problem set](../notebooks/08_scaling.ipynb) · [Outlier Detection and Treatment](../notes/06_outliers.md) · [Numerical Feature Engineering](../notes/17_numerical_features.md) · [Regularization and Implicit Bias](../notes/49_regularization.md)

Further reading · [Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html) · [Pipeline](https://scikit-learn.org/stable/modules/compose.html)
