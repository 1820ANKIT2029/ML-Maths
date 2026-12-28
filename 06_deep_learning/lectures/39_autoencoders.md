# 06.5a · Autoencoder Foundations

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/39_autoencoders.md) · [Full lecture](../lectures/39_autoencoders.md) · [Problem set](../notebooks/39_autoencoders.ipynb)

**Syllabus coverage.** Foundations (Vanilla, DAE, SAE, CAE)

## 1. Why would a network learn anything by copying its input?

Storing a complete photograph is easy with enough memory. Storing it in a tiny code forces a choice about what matters.

An autoencoder maps inputs into latent features and reconstructs them. Constraints determine which features survive.

![input or corruption → encode → latent code → reconstruct clean input](../diagrams/39_autoencoders.svg)

## 2. Mathematical formulation

Restrict the information that can cross the bottleneck and measure what the decoder can recover from it. Keep a clean reconstruction target when corrupting inputs.

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d input |
| $W,U$ | d by h and h by d maps |
| $H$ | codes |
| $f,g$ | nonlinearities |
| $\widetilde X,\hat X$ | encoder input and reconstruction |
| $\lambda$ | sparsity strength |

$$
H=f(\widetilde XW),\quad \hat X=g(HU)\tag{1}
$$

A vanilla autoencoder uses the same input and target. A denoising autoencoder (DAE) uses corrupted input $\widetilde X$ and clean target $X$. A sparse autoencoder (SAE) penalizes code activity.

$$
L=\frac{\|X-\hat X\|_F^2}{2n}+\frac{\lambda}{n}\sum_{i,j}|H_{ij}|\tag{2}
$$

Set $\lambda=0$ for plain reconstruction. A contractive autoencoder (CAE) penalizes the encoder Jacobian norm instead. CAE can also mean a convolutional autoencoder, which uses spatial weight sharing. State which meaning is intended.

**Key assumptions.** A useful bottleneck needs a constraint or corruption process that rules out trivial copying. The linear PCA argument also assumes centered inputs.

#### Which shortcut does the constraint prevent?

A vanilla autoencoder can copy the input when capacity permits. A denoising autoencoder (DAE) receives corrupted inputs but predicts clean targets. A sparse autoencoder (SAE) charges for active coordinates. A contractive encoder penalizes local sensitivity. For one input column $x$, encoder columns $w_j$ and $h=f(W^\top x+b)$,

$$
\left\|\frac{\partial h}{\partial x}\right\|_F^2=\sum_j f'(w_j^\top x+b_j)^2\|w_j\|_2^2.\tag{3}
$$

Jacobian row $j$ equals $f^{\prime}(w_j^\top x+b_j)w_j^\top$. Summing the squared row lengths gives the formula. A saturated sigmoid may contribute little even when its output is near one. This distinguishes sensitivity from sparsity.

## 3. A worked example

Find entry $(1,1)$ of **Codes** by pairing the first row of **Input rows** with the first column of **Encoder**. Predict the output shape first.

![Input rows times Encoder gives Codes.](../diagrams/matrix/39_autoencoders.svg)

$$
\begin{bmatrix}2&0\\0&2\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}1\\1\\1\end{bmatrix}\tag{4}
$$

The first entry is $(2)(1/2) + (0)(1/2)=1$. All three inputs collapse to the same scalar 1. No deterministic decoder can recover which input produced it.

## 4. What reconstruction minimizes squared loss for equal codes?

For all rows assigned code $h$, choose one output $u$. Differentiating $\sum_i\|x_i-u\|^2$ gives $2nu-2\sum_i x_i$. The best reconstruction is their mean.

### Why is a linear bottleneck related to PCA?

For centered rows $X$ and orthonormal encoder columns $W$, tie decoder weights to $U=W^\top$. Expand the squared residual using $W^\top W=I$.

$$
\|X-XWW^\top\|_F^2=\|X\|_F^2-\operatorname{tr}(W^\top X^\top XW).\tag{5}
$$

Write $X^\top X=\sum_i\lambda_i v_i v_i^\top$ in an orthonormal eigenbasis with descending eigenvalues. The captured trace is $\sum_i\lambda_i a_i$ with $a_i=\|W^\top v_i\|^2\in[0,1]$ and $\sum_i a_i=\operatorname{tr}(W^\top W)=h$. Moving any available weight from lower to higher eigenvalues can only increase this sum, so it is bounded by $\sum_{i=1}^h\lambda_i$. The leading $h$ eigenvectors attain the bound. An arbitrary orthogonal rotation within the selected subspace has the same loss.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Code width | bottleneck capacity | lossy collapse | trivial copying |

**Strength.** Learns features from unlabeled data.

**Limitation.** Low reconstruction loss need not imply class separation.

**Time and space.** Dense encoding and decoding take $O(ndh)$ work and store $O(dh+nh)$ parameters and codes.

## 6. Experiment

Compare the shared-code decoder with the best linear rank-one projection on the centered version of the same sample.

<details>
<summary>Interpret the result</summary>

A code can preserve the sum while losing differences. Measure reconstruction after changing the encoder direction.

</details>

## 7. Problem set

1. What reconstruction minimizes squared loss for equal codes?
2. Find entry $(1,1)$ of **Codes** by pairing the first row of **Input rows** with the first column of **Encoder**. Predict the output shape first.
3. Compare the shared-code decoder with the best linear rank-one projection on the centered version of the same sample.

[Work through the calculations](../notebooks/39_autoencoders.ipynb) · [Variational and Quantized Autoencoders](../notes/40_variational_autoencoders.md) · [Latent-Space Applications](../notes/42_latent_applications.md)

Further reading · [Stanford CS229 lecture notes](https://cs229.stanford.edu/notes2022fall/main_notes.pdf)
