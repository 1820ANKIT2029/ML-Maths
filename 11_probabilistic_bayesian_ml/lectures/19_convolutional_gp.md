# 11.3e · Convolutional Gaussian Processes

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/19_convolutional_gp.md) · [Lecture](../lectures/19_convolutional_gp.md) · [Notebook](../notebooks/19_convolutional_gp.ipynb)

**Syllabus coverage.** Convolutional GPs

## 1. How can a kernel recognize the same small pattern in different locations?

A convolutional GP places one random function on patches and combines its responses across an image or sequence. A recurring motif contributes even if it moves. The covariance between two inputs follows from all pairwise patch similarities.

![Convolutional Gaussian Processes · P1 and P2 are two patches from the same input. Sharing g correlates their responses. Treating them as independent would omit cross terms.](../diagrams/19_convolutional_gp.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x^{[p]}$ | patch p of input x |
| $P$ | patch count |
| $g$ | zero-mean GP on patches |
| $k_g$ | patch covariance function |
| $w_p$ | pooling weight |
| $K_g$ | Gram matrix of all patches |
| $W$ | matrix mapping patch responses to their inputs |

$$
f(x)=\sum_{p=1}^P w_p g(x^{[p]}),\qquad k_f(x,x')=\sum_{p,q}w_pw_q k_g(x^{[p]},x'^{[q]})\tag{1}
$$

Expand the expectation of $f(x)f(x')$ and use linearity. Every cross-patch term comes from the same GP. Equal weights make the output invariant to permutations of the extracted patch collection. Image translations can still alter the collection near boundaries.

$$
K_f=WK_gW^\top,\qquad a^\top K_fa=(W^\top a)^\top K_g(W^\top a)\ge0\tag{2}
$$

Each row of W pools patches from one input. The quadratic form is nonnegative for every real vector a, proving kernel validity. Train using GP marginal likelihood or a variational bound with inducing patches. Position-dependent weights can encode location preferences.

## 3. A worked example

Multiply **Patch averages** by **Patch features**. Predict the shape of **Image features** and compute its top-left entry.

![Patch averages times Patch features gives Image features](../diagrams/matrix/19_convolutional_gp.svg)

$$
\begin{bmatrix}1/2&1/2&0&0\\0&0&1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\0&1\\1&0\end{bmatrix}=\begin{bmatrix}1/2&1/2\\1/2&1/2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (1/2)(0) + (0)(0) + (0)(1)=1/2$. For a linear patch kernel both two-patch images have pooled vector (0.5,0.5). Their self and cross covariances all equal 0.5. A task that depends on order needs additional position information.

### When does averaging two patch responses reduce variance?

Suppose both responses have variance v and correlation r. Use equal weights and include both cross terms.

$$
\operatorname{Var}((g_1+g_2)/2)=\tfrac14(2v+2rv)=v(1+r)/2\tag{4}
$$

Independent responses halve the variance. Identical responses give no variance reduction. Simply counting patches overstates independent evidence.

## 4. Why do negative pooling weights still yield a valid kernel?

The quadratic form uses the same linear map on both sides. Signs affect covariance entries while preserving nonnegative total variance.

### What changes if the patch function is sampled independently per position?

Cross-position covariances vanish. The model no longer compares a motif in the first position with the same motif in the second position through the shared function.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Patch width | local receptive field | misses full motifs | few reusable patterns |

**Strength.** Encodes local reuse while preserving GP uncertainty.

**Assumptions and limitations.** Uniform pooling discards layout and simple sums can miss interactions.

**Time and space.** For n inputs with P patches, direct construction uses $O(n^2P^2)$ patch comparisons. A fully materialized patch Gram matrix uses $O(n^2P^2)$ space.

## 6. Experiment

Build a radial patch Gram matrix and pool it twice. Compare two reversed patch collections under equal and asymmetric weights.

<details>
<summary>Worked solution</summary>

Uniform averaging makes the two input rows identical. Both resulting kernels should be positive semidefinite.

</details>

## 7. Problem set

1. Why do negative pooling weights still yield a valid kernel?
2. What changes if the patch function is sampled independently per position?
3. Build a radial patch Gram matrix and pool it twice. Compare two reversed patch collections under equal and asymmetric weights.

[Open the problem set](../notebooks/19_convolutional_gp.ipynb) · [Deep Gaussian Processes](../notes/18_deep_gp.md) · [Gaussian Process Kernel Design](../notes/21_kernel_design.md)

Further reading · [ConvGP](https://arxiv.org/abs/1709.01894) · [GPML](https://gaussianprocess.org/gpml/chapters/)
