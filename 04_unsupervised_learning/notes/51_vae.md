# 04.7.b · Variational Autoencoders (VAE)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/51_vae.ipynb)

## 1. How do we differentiate through random sampling?

A decoder receives a fresh draw at each update. To measure the effect of changing a distribution parameter, imagine repeating the experiment with the same underlying noise.

A VAE learns a distribution of possible codes for each input and a decoder that generates observations.

```text
encoder -> mean --------+
        -> log variance +--> sample z --> decoder
noise E ----------------+       |
                              KL to prior on encoder
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $M,L$ | Encoder means and log variances $n\times r$ |
| $E$ | Independent standard normal noise matrix |
| $Z$ | Sampled latent codes |
| $q_\phi,p_\theta$ | Approximate posterior and decoder likelihood |
| $p(z)$ | Standard Gaussian prior |

$$
Z=M+\exp(L/2)\odot E\qquad\tag{1}
$$

Each $L_{ij}$ is the logarithm of a variance. Its exponential is positive, and the square root gives $e^{L_{ij}/2}$. The product $\odot$ acts entry by entry. The sampled code is a differentiable function of the encoder outputs for fixed noise.

$$
\mathcal L_i=E_{q_\phi}[\log p_\theta(x_i\mid z)]-\tfrac12\sum_j(M_{ij}^2+e^{L_{ij}}-1-L_{ij})\qquad\tag{2}
$$

For one row write $q=q_\phi(z\mid x)$, a diagonal Gaussian with positive variances. Inserting its density and applying Jensen's inequality gives

$$
\log p_\theta(x)
=\log E_q\!\left[\frac{p_\theta(x\mid z)p(z)}{q(z)}\right]
\ge E_q[\log p_\theta(x\mid z)]-\operatorname{KL}(q\Vert p).
$$

The gap is $\operatorname{KL}(q\Vert p_\theta(z\mid x))$, by Bayes' rule. It vanishes when $q$ equals the true posterior. The prior KL splits into coordinates because both densities factor. With mean $m$ and log variance $l$, each contribution is

$$
E_q\!\left[\log\frac{q(z_j)}{p(z_j)}\right]
=\tfrac12 E_q[z_j^2-l-e^{-l}(z_j-m)^2]
=\tfrac12(m^2+e^l-1-l).
$$

Here $E_q[(z_j-m)^2]=e^l$. Moving randomness into $E$ makes derivatives through the sample possible. Minimize the negative mean bound using stochastic gradients.

## 3. A pathwise derivative in one dimension

Let $m$ denote the posterior mean, $l$ the log variance and $\epsilon$ standard normal noise. Write $z=m+e^{l/2}\epsilon$. For observation $x$ use the simple decoder loss $f=(z-x)^2/2$. Holding the noise fixed gives

$$
\frac{\partial f}{\partial m}=z-x,\qquad \frac{\partial f}{\partial l}=\tfrac12(z-x)(z-m).\qquad\tag{3}
$$

Averaging this log-variance gradient over the noise gives $e^l/2$ since the linear noise term has zero mean. This equals the derivative of $E[f]=((m-x)^2+e^l)/2$. For the negative bound, the prior KL adds derivatives $m$ and $(e^l-1)/2$ with respect to $m$ and $l$.

## 4. A worked example

![Noise scale multiplied by Noise gives Perturbation.](../diagrams/51_vae.svg)

Find entry $(1,1)$ of **Perturbation**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}2&0\\0&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-2\end{bmatrix}=\begin{bmatrix}2\\-1\end{bmatrix}\qquad\tag{4}
$$

For one row with mean $(1,0)$ and variances $(4,0.25)$, the noise produces code $(3,-1)$. The log variances sum to zero. The KL cost is $(1+4+0.25-2)/2=1.625$.

## 5. Algorithm and assumptions

1. Predict mean and log variance.
2. Sample a differentiable latent code.
3. Balance reconstruction likelihood and prior divergence.

**When to use it.** Probabilistic representation learning and generation. The approximate posterior and decoder family capture the data reasonably.

**A point to watch.** Log variance must be halved before exponentiating into standard deviation.

## 6. Experimental design

**Preprocessing Required:** Use bounded inputs. Bernoulli likelihoods here describe binary pixels.

**Evaluation design:** Keep an independent sample for evaluation. Fit parameters on training rows only and compare the diagnostic at two training budgets. Reconstruction error is a proxy for representation quality, not a normalized likelihood.

**Sanity Check:** Track reconstruction and KL separately on validation rows.

**Question for the experiment.** After more training, how do the reconstructions and prior samples compare? Why might reconstruction alone miss a poor latent distribution?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Latent width | Capacity | Coarse samples | Unused dimensions |
| KL weight | Prior pressure | Irregular latent space | Posterior collapse |

**Strengths (Pros):**

- Prior sampling
- Explicit uncertainty

**Weaknesses (Cons):**

- Approximate inference
- Loss balancing

**Time & Space Complexity:** For $P$ network parameters and one draw per row, $T$ epochs cost $O(TnP)$ time with $O(P)$ parameter storage plus activations. One sample is one decoder pass.

</details>

## 7. Problems

1. When does a single latent coordinate have zero KL cost?
2. Derive the sample gradient with respect to log variance and verify that its expectation matches the derivative of the expected reconstruction loss.
3. Compare the pathwise gradient with a central finite difference using identical noise for both perturbations.

<details>
<summary>Solution to problem 1</summary>

Exactly when the mean is zero and variance is one. Both $m^2$ and $e^l-1-l$ are nonnegative, and the exponential lies strictly above its tangent at zero for $l\ne0$.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/51_vae.ipynb) · [Autoencoders (AE)](50_autoencoders.md) · [Restricted Boltzmann Machines (RBM)](52_rbm.md)
