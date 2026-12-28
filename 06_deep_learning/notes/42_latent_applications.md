# 06.5d · Latent-Space Applications

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/42_latent_applications.md) · [Full lecture](../lectures/42_latent_applications.md) · [Problem set](../notebooks/42_latent_applications.ipynb)

### 1. The Big Picture (What & Why)

**What does reconstruction error measure in latent-space applications?**

A sensor usually follows a line. An extreme reading along that line may reconstruct perfectly while a small perpendicular deviation looks unusual.

Learned codes support dimensionality reduction, compression and anomaly scoring. Each application needs a different evaluation criterion.

### 2. How It Works (Intuition & Algorithm)

Center with training statistics, project to a lower-dimensional space and map back. Compare the discarded component against a threshold selected on validation data.

~~~text
fit encoder
   |
   +--> latent features
   |
   +--> reconstruct or transmit
   |
   +--> measure task loss
~~~

### 3. Visual / Diagram

![fit encoder → latent features → reconstruct or transmit → measure task loss](../diagrams/42_latent_applications.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Reconstructions** by pairing the first row of **Observations** with the first column of **Projection**. Predict the output shape first.

![Observations times Projection gives Reconstructions.](../diagrams/matrix/42_latent_applications.svg)

$$
\begin{bmatrix}10&10\\1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&1/2\\1/2&1/2\end{bmatrix}=\begin{bmatrix}10&10\\0&0\end{bmatrix}\tag{3}
$$

The first entry is $(10)(1/2) + (10)(1/2)=10$. The first row is reproduced exactly while the second becomes zero. Its squared residual is 2.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Code dimension | capacity and rate | loss of structure | weak anomaly contrast |

**Strength.** One representation can serve several tasks.

**Limitation.** Distance in code space depends on its parameterization.

**Time and space.** Linear projection and reconstruction cost $O(ndh)$ time with $O(nh)$ transmitted values before quantization.

### 6. Practical Checks & Companion Notebook

**Experiment.** Fit a one-dimensional linear autoencoder by SVD on normal samples. Calibrate the residual threshold on separate normal data and test two anomaly directions.

**Sanity check.** The detector can miss large in-subspace shifts. Compare detection fractions for matched magnitudes.

[Open the problem set](../notebooks/42_latent_applications.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Can we infer disentangled axes from perfect reconstruction?

<details>
<summary>Worked argument</summary>

For an invertible transformation $A$ on the code, compose the encoder with $A$ and the decoder with $A^{-1}$. The two maps cancel, leaving reconstruction unchanged while the coordinates may mix several factors. With tied orthonormal weights, an orthogonal rotation and its transpose already give this ambiguity. Additional assumptions or supervision are needed.

</details>

**Related topics.** [Autoencoder Foundations](../notes/39_autoencoders.md) · [Variational and Quantized Autoencoders](../notes/40_variational_autoencoders.md)
