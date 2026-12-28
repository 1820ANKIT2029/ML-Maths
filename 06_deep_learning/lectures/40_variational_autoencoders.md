# 06.5b · Variational and Quantized Autoencoders

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/40_variational_autoencoders.md) · [Full lecture](../lectures/40_variational_autoencoders.md) · [Problem set](../notebooks/40_variational_autoencoders.ipynb)

**Syllabus coverage.** VAEs (VAE, CVAE, beta-VAE, VQ-VAE/v2, VQGAN)

## 1. Why penalize a code distribution that reconstructs well?

Sampling arbitrary codes from an ordinary autoencoder may land in regions the decoder never encountered.

A variational autoencoder learns a distribution over latent codes and balances reconstruction against agreement with a prior.

![input → mean and log variance → sample latent → likelihood and KL](../diagrams/40_variational_autoencoders.svg)

## 2. Mathematical formulation

Predict a mean and variance for every latent coordinate. Transform independent noise into a sample and charge for both reconstruction error and departure from the prior.

| Symbol | Meaning and shape |
|---|---|
| $M,L$ | n by h means and log variances |
| $E$ | independent standard normal noise |
| $Z$ | sampled latent rows |
| $q,p$ | posterior approximation and model |
| $x_i,z$ | observed example and latent sample |
| $\beta$ | weight on divergence from the standard normal prior |

$$
Z=M+\exp(L/2)\odot E\tag{1}
$$

For a standard normal prior, expand the log ratio of the two Gaussian densities. Under the approximate posterior the centered squared deviation divided by its variance has expectation one, and the uncentered second moment is mean squared plus variance.

$$
\mathcal L_i=E_{q}[\log p(x_i\mid z)]-\frac{\beta}{2}\sum_j(M_{ij}^2+e^{L_{ij}}-1-L_{ij})\tag{2}
$$

For one observation $x$, substitute $p(z\mid x)=p(x\mid z)p(z)/p(x)$ in the posterior divergence. Rearranging gives $\log p(x)=E_q[\log p(x\mid z)]-D_{\rm KL}(q\Vert p(z))+D_{\rm KL}(q\Vert p(z\mid x))$ when the terms are finite. The last term is nonnegative, so the displayed objective at $\beta=1$ is a lower bound, tight when $q$ equals the posterior. A beta-VAE changes the KL weight. A conditional VAE (CVAE) supplies side information to the encoder and decoder and may condition the prior too.

**Key assumptions.** The analytic KL expression assumes a diagonal Gaussian posterior and a standard normal prior. Codebook models need a separate discrete treatment.

#### What if a code must be a symbol?

Given encoder output $u$ and a learned codebook with rows $e_j^\top$, **[VQ-VAE](https://arxiv.org/abs/1711.00937)** selects $k=\arg\min_j\|u-e_j\|^2$. Write $\operatorname{sg}$ for a value whose derivative is stopped. A common auxiliary loss is

$$
L_{\rm code}=\|\operatorname{sg}(u)-e_k\|^2+\lambda\|u-\operatorname{sg}(e_k)\|^2.\tag{3}
$$

The first term moves the selected embedding. The second encourages encoder commitment with weight $\lambda$. A straight-through approximation passes reconstruction gradients to the encoder. **VQ-VAE-2** uses codes at multiple resolutions. **[VQGAN](https://arxiv.org/abs/2012.09841)** adds perceptual and adversarial training for the image tokenizer. A separate prior can learn to generate sequences of code indices.

## 3. A worked example

Find entry $(1,1)$ of **Sample offset** by pairing the first row of **Standard deviations** with the first column of **Noise**. Predict the output shape first.

![Standard deviations times Noise gives Sample offset.](../diagrams/matrix/40_variational_autoencoders.svg)

$$
\begin{bmatrix}1&0\\0&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\-1\end{bmatrix}=\begin{bmatrix}1/2\\-2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1/2) + (0)(-1)=1/2$. Adding mean $(1,0)$ gives sample $(1.5,-2)$. The log variances are 0 and $\log4$, distinct from log standard deviations.

## 4. Why does the reparameterization permit an ordinary gradient?

At fixed noise the random sample is a differentiable function. Its derivatives in mean and log variance are 1 and $(z-\mu)/2$ respectively. Taking the expectation of those pathwise derivatives is valid when the differentiated integrand is locally bounded in magnitude by an integrable function of the noise.

### What does the prior charge for a displaced mean?

Take one Gaussian latent variable with approximate posterior $\mathcal N(\mu,s^2)$ and prior $\mathcal N(0,1)$. Integrate their log-density difference using $E[z^2]=s^2+\mu^2$.

$$
D_{\rm KL}=\tfrac12(\mu^2+s^2-1-\log s^2).\tag{5}
$$

At unit variance, moving the mean from zero to two costs two nats. Driving the variance to zero also makes the penalty diverge.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| KL weight | prior pressure | poor prior sampling | latent collapse |

**Strength.** A prior supplies a sampling rule.

**Limitation.** The latent variables need not have unique meanings.

**Time and space.** Sampling and diagonal KL take $O(nh)$ time and memory beyond encoder and decoder passes.

## 6. Experiment

Vary one posterior log variance and compare the analytic KL with a Monte Carlo log-density ratio.

<details>
<summary>Interpret the result</summary>

At zero mean and zero log variance the two distributions agree. Monte Carlo noise increases at extreme scales.

</details>

## 7. Problem set

1. Why does the reparameterization permit an ordinary gradient?
2. Find entry $(1,1)$ of **Sample offset** by pairing the first row of **Standard deviations** with the first column of **Noise**. Predict the output shape first.
3. Vary one posterior log variance and compare the analytic KL with a Monte Carlo log-density ratio.

[Work through the calculations](../notebooks/40_variational_autoencoders.ipynb) · [Autoencoder Foundations](../notes/39_autoencoders.md) · [Likelihood, Flows and Autoregressive Models](../notes/45_generative_models.md)

Further reading · [Research paper · arXiv 1312.6114](https://arxiv.org/abs/1312.6114)
