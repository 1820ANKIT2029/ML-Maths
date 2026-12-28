# 06.5d · Latent-Space Applications

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/42_latent_applications.md) · [Full lecture](../lectures/42_latent_applications.md) · [Problem set](../notebooks/42_latent_applications.ipynb)

**Syllabus coverage.** Applications (Dim Reduction, Anomaly Detection, Compression, Disentanglement, Latent Space)

## 1. What does reconstruction error measure in latent-space applications?

A sensor usually follows a line. An extreme reading along that line may reconstruct perfectly while a small perpendicular deviation looks unusual.

Learned codes support dimensionality reduction, compression and anomaly scoring. Each application needs a different evaluation criterion.

![fit encoder → latent features → reconstruct or transmit → measure task loss](../diagrams/42_latent_applications.svg)

## 2. Mathematical formulation

Center with training statistics, project to a lower-dimensional space and map back. Compare the discarded component against a threshold selected on validation data.

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d centered data |
| $U$ | d by h orthonormal basis |
| $Z$ | latent coordinates |
| $s_i$ | reconstruction score |
| $x_i$ | input row i written as a column |

$$
Z=XU,\qquad \hat X=ZU^\top\tag{1}
$$

For a linear autoencoder with tied orthonormal weights the reconstructed point is its projection. Since $U^\top U=I$, the residual satisfies $U^\top(x_i-UU^\top x_i)=0$ and the projection has squared norm $\|U^\top x_i\|^2$. Pythagoras gives the score below.

$$
s_i=\|x_i-UU^\top x_i\|^2=\|x_i\|^2-\|U^\top x_i\|^2\tag{2}
$$

For a target normal false-alarm rate, estimate the corresponding score quantile on independent normal examples. Compression requires quantization and a bit budget. For disentanglement test whether controlled interventions change the intended factor without changing others.

**Key assumptions.** The orthogonal projection formula uses centered examples and orthonormal basis columns. Anomaly thresholds require representative validation examples.

## 3. A worked example

Find entry $(1,1)$ of **Reconstructions** by pairing the first row of **Observations** with the first column of **Projection**. Predict the output shape first.

![Observations times Projection gives Reconstructions.](../diagrams/matrix/42_latent_applications.svg)

$$
\begin{bmatrix}10&10\\1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&1/2\\1/2&1/2\end{bmatrix}=\begin{bmatrix}10&10\\0&0\end{bmatrix}\tag{3}
$$

The first entry is $(10)(1/2) + (10)(1/2)=10$. The first row is reproduced exactly while the second becomes zero. Its squared residual is 2.

## 4. Can we infer disentangled axes from perfect reconstruction?

For an invertible transformation $A$ on the code, compose the encoder with $A$ and the decoder with $A^{-1}$. The two maps cancel, leaving reconstruction unchanged while the coordinates may mix several factors. With tied orthonormal weights, an orthogonal rotation and its transpose already give this ambiguity. Additional assumptions or supervision are needed.

### Can reconstruction identify every anomaly?

Project onto the first coordinate of a two-dimensional observation. Compare a large on-axis point with a small perpendicular displacement.

$$
P=\operatorname{diag}(1,0),\quad \|(I-P)(100,0)^\top\|^2=0,\quad \|(I-P)(0,1)^\top\|^2=1.\tag{4}
$$

The on-axis point might be far outside the training distribution. Reconstruction alone ignores rarity within the retained subspace.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Code dimension | capacity and rate | loss of structure | weak anomaly contrast |

**Strength.** One representation can serve several tasks.

**Limitation.** Distance in code space depends on its parameterization.

**Time and space.** Linear projection and reconstruction cost $O(ndh)$ time with $O(nh)$ transmitted values before quantization.

## 6. Experiment

Fit a one-dimensional linear autoencoder by SVD on normal samples. Calibrate the residual threshold on separate normal data and test two anomaly directions.

<details>
<summary>Interpret the result</summary>

The detector can miss large in-subspace shifts. Compare detection fractions for matched magnitudes.

</details>

## 7. Problem set

1. Can we infer disentangled axes from perfect reconstruction?
2. Find entry $(1,1)$ of **Reconstructions** by pairing the first row of **Observations** with the first column of **Projection**. Predict the output shape first.
3. Fit a one-dimensional linear autoencoder by SVD on normal samples. Calibrate the residual threshold on separate normal data and test two anomaly directions.

[Work through the calculations](../notebooks/42_latent_applications.ipynb) · [Autoencoder Foundations](../notes/39_autoencoders.md) · [Variational and Quantized Autoencoders](../notes/40_variational_autoencoders.md)

Further reading · [Research paper · arXiv 1804.03599](https://arxiv.org/abs/1804.03599)
