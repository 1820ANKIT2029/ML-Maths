# 08.1l · Image Generation and Synthesis

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/12_image_synthesis.md) · [Lecture](../lectures/12_image_synthesis.md) · [Notebook](../notebooks/12_image_synthesis.ipynb)

**Syllabus coverage.** Image Generation & Synthesis

## 1. How can a model generate several plausible images from the same description?

Image synthesis learns a distribution over possible images. A random latent code can change texture, color or layout while a condition fixes the requested content. A linear example makes the sources of variation visible.

![Two latent coordinates → A shared output direction → Two possible patterns](../diagrams/12_image_synthesis.svg)

Fix the desired content, sample a random vector and map it to an output. To measure whether different latent coordinates matter, compare image features across repeated draws under that same condition.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $z$ | d latent coordinates with mean zero and identity covariance |
| $W$ | p by d generator |
| $\mu$ | mean pixel vector for a fixed condition |
| $x$ | p output intensities |
| $C$ | output covariance |
| $G,D$ | generator and discriminator functions |
| $p_{\rm data}$ | distribution of observed images |
| $L_D,L_G$ | classification loss and generator loss |

$$
x=\mu+Wz,\qquad C=E[(x-\mu)(x-\mu)^\top]=WW^\top\tag{1}
$$

Substitute the generator and use $E[zz^\top]=I$. Only directions in the column space of $W$ can vary. A nonlinear generator can produce more complex changes. In a GAN a discriminator $D$ scores real data and generated samples $G(z)$.

$$
L_D=-\mathbb E_{x\sim p_{\rm data}}\log D(x)-\mathbb E_z\log(1-D(G(z))),\qquad L_G=-\mathbb E_z\log D(G(z))\tag{2}
$$

These are discriminator and non-saturating generator losses. Update each network while fixing the other. Diffusion uses noise prediction as a different training signal. Inspect both fidelity and diversity across seeds. A realistic single sample says little about mode coverage.

## 3. A worked example

Use **Generator** as the left matrix and **Noise draws** as the right. Predict the shape of **Image deviations** and compute the top-left entry.

![Generator times Noise draws gives Image deviations](../diagrams/matrix/12_image_synthesis.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&-1\\1&1\end{bmatrix}=\begin{bmatrix}1&-1\\1&1\\2&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(1)=1$. Each column describes one sample relative to its mean. Feature three equals the sum of features one and two. Its variance is two under independent unit-variance latent inputs.

## 4. Why does squared reconstruction alone blur alternative targets?

If a pixel is equally likely zero or one, expected squared error is $\frac12t^2+\frac12(t-1)^2$. Its derivative $2t-1$ vanishes at gray 0.5, although neither possible image is gray.

### Which direction has no variation in the example?

For $v=(1,1,-1)^\top$, $W^\top v=0$. Therefore the variance along that direction is $v^\top WW^\top v=\|W^\top v\|^2=0$. Having three output coordinates does not make three independently variable features.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Latent width | available factors | restricted variation | higher sampling cost |

**Strength.** A condition can leave room for diverse realizations.

**Assumptions and limitations.** The linear covariance identity assumes whitened noise. A nonlinear generator can ignore some latent inputs.

**Time and space.** The linear example uses $O(pd)$ work per draw and $O(pd)$ parameters.

## 6. Experiment

Use a linear generator to compare empirical and predicted feature covariances as the number of draws grows.

<details>
<summary>Interpret the diagnostic</summary>

The covariance error tends to fall with more samples. The third output always equals the sum of the first two.

</details>

## 7. Problem set

1. Why does squared reconstruction alone blur alternative targets?
2. Use **Generator** as the left matrix and **Noise draws** as the right. Predict the shape of **Image deviations** and compute the top-left entry.
3. Use a linear generator to compare empirical and predicted feature covariances as the number of draws grows.

[Open the problem set](../notebooks/12_image_synthesis.ipynb) · [Super-Resolution and Restoration](../notes/13_restoration.md) · [Diffusion-Based Generation](../notes/22_diffusion_generation.md)

Further reading · [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) · [DDPM](https://arxiv.org/abs/2006.11239)
