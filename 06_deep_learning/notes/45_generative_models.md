# 06.6c · Likelihood, Flows and Autoregressive Models

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/45_generative_models.md) · [Full lecture](../lectures/45_generative_models.md) · [Problem set](../notebooks/45_generative_models.ipynb)

### 1. The Big Picture (What & Why)

**How do different generators assign probability to an observation?**

Explaining an observation can mean averaging over latent causes, changing coordinates or predicting one component at a time.

VAEs optimize a likelihood bound. Invertible flows account for volume changes. Autoregressive models multiply normalized conditional probabilities.

### 2. How It Works (Intuition & Algorithm)

Ask how the model assigns probability to a complete observation. Track changes of volume for an invertible map, or combine conditional probabilities for a sequence.

~~~text
observed data
   |
   +--> factor or transform
   |
   +--> local log terms
   |
   +--> total likelihood
~~~

### 3. Visual / Diagram

![observed data → factor or transform → local log terms → total likelihood](../diagrams/45_generative_models.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x,z$ | data and latent vectors |
| $f$ | data-to-base bijection |
| $J_f$ | Jacobian |
| $p_0$ | base density |
| $q$ | approximate posterior |
| $p_X,p$ | data density and modeled probability |

$$
\log p_X(x)=\log p_0(f(x))+\log|\det J_f(x)|\tag{1}
$$

An infinitesimal data volume becomes a base volume multiplied by the absolute determinant. For a triangular affine coupling $z_1=x_1$, $z_2=e^{s(x_1)}x_2+t(x_1)$ the log determinant is $s(x_1)$.

$$
\log p(x)=\sum_i\log p(x_i\mid x_{<i})\ge E_q[\log p(x,z)-\log q(z\mid x)]\tag{2}
$$

The equality is the chain rule. For $p(x)>0$ assume $q(z\mid x)$ is supported where $p(z\mid x)>0$ and the log terms are integrable. Substituting $p(x,z)=p(x)p(z\mid x)$ turns the expectation into $\log p(x)-D_{\rm KL}(q(z\mid x)\Vert p(z\mid x))$. Nonnegative divergence proves the inequality. Equality requires the exact posterior.

**Key assumptions.** A density obtained by change of variables requires a differentiable bijection with nonsingular Jacobian almost everywhere on the modeled support.

#### Which quantity is tractable?

A VAE optimizes the ELBO through an approximate posterior. VQ-VAE and VQ-VAE-2 assign discrete codes at one or more scales. A likelihood assigned to a code sequence alone does not specify a normalized image density without a decoder distribution.

**RealNVP** uses affine coupling with a triangular Jacobian. **Glow** mixes channels by an invertible matrix $W$. Applying $W$ separately at $L$ sites makes the Jacobian block diagonal with $L$ copies of $W$. The log volume term is $L\log|\det W|$ regardless of statistical dependence between sites. **MAF** makes each transformation depend on earlier coordinates, allowing parallel density evaluation but sequential sampling. **Neural spline flows (NSF)** replace simple scalar maps with monotone splines.

**PixelCNN** implements the probability chain rule with masked convolutions. **PixelSNAIL** also uses attention to earlier sites. **WaveNet** uses dilated causal convolutions on audio samples. In each, testing whether later inputs can affect earlier predictions is a direct check of the claimed factorization.

#### Worked example

Find entry $(1,1)$ of **Base point** by pairing the first row of **Triangular map** with the first column of **Input**. Predict the output shape first.

![Triangular map times Input gives Base point.](../diagrams/matrix/45_generative_models.svg)

$$
\begin{bmatrix}2&0\\1&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\4\end{bmatrix}=\begin{bmatrix}2\\3\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1) + (0)(4)=2$. The transformed point is $(2,3)$. The determinant is one, so this map preserves area despite stretching the first coordinate.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Flow depth | number of transformations | restricted density | high compute |

**Strength.** Normalized likelihood enables direct scoring in suitable models.

**Limitation.** High likelihood need not imply perceptually good samples.

**Time and space.** For $d$ variables a triangular log determinant costs $O(d)$ beyond network work. Autoregressive sampling requires $d$ successive conditionals.

### 6. Practical Checks & Companion Notebook

**Experiment.** Check a triangular change of variables by inverse mapping and numerical integration in two dimensions.

**Sanity check.** The corrected integral should stay near one. A finite grid can still miss probability in the tails. Compare the measured mass with the expected mass when the determinant is omitted.

[Open the problem set](../notebooks/45_generative_models.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why can a flow have a simple determinant and a complicated inverse calculation?

<details>
<summary>Worked argument</summary>

Triangular Jacobians have determinants equal to the product of diagonal entries. But a transform conditioned on earlier original coordinates may require sequential recovery of those coordinates on inversion. Direction matters for speed.

</details>

**Related topics.** [Variational and Quantized Autoencoders](../notes/40_variational_autoencoders.md) · [Decoder-Only Transformers](../notes/37_decoders.md)
