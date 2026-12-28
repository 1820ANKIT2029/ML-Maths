# 06.6a · Generative Adversarial Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/43_gans.md) · [Full lecture](../lectures/43_gans.md) · [Problem set](../notebooks/43_gans.ipynb)

**Syllabus coverage.** GANs (Vanilla, DCGAN, cGAN, WGAN/WGAN-GP, LSGAN, ProGAN, StyleGAN v1-v3, CycleGAN, Pix2Pix, BigGAN, GigaGAN, 3D-GAN, Video GAN)

## 1. What does a discriminator teach a generator?

Suppose generated samples cover only one of two common patterns. A classifier can detect the missing pattern even without an explicit distance between examples.

A GAN trains a generator to produce samples and a discriminator to distinguish generated samples from real ones.

![noise and conditions → generator → real or fake score → alternate updates](../diagrams/43_gans.svg)

## 2. Mathematical formulation

Alternate two updates. First teach the discriminator to separate real and generated data. Then differentiate its output through generated samples to improve the generator.

| Symbol | Meaning and shape |
|---|---|
| $G,D$ | generator and discriminator |
| $z$ | latent noise |
| $p,q$ | real and generated mass vectors |
| $d$ | discriminator probability vector |
| $x,i$ | real sample and discrete support index |

$$
\min_G\max_D\ E_x\log D(x)+E_z\log(1-D(G(z)))\tag{1}
$$

For a finite outcome space and fixed generator the discriminator objective is $p^\top\log d+q^\top\log(\mathbf1-d)$. Each coordinate can be optimized separately.

$$
\frac{p_i}{d_i}-\frac{q_i}{1-d_i}=0\quad\Rightarrow\quad d_i^*=\frac{p_i}{p_i+q_i}\tag{2}
$$

For $p_i,q_i>0$, the second derivative is $-p_i/d_i^2-q_i/(1-d_i)^2<0$. On the closed interval the optimum is one for real-only mass and zero for generated-only mass, using $0\log 0=0$. When both masses vanish every score is optimal. Finite sigmoid logits can only approach the endpoint scores. If real and generated distributions coincide, every occupied point has optimal score one half. During training the common non-saturating generator minimizes $-E_z\log D(G(z))$ for stronger early gradients.

**Key assumptions.** The pointwise discriminator optimum assumes enough capacity and fixed generator probabilities. Actual alternating updates need not attain that optimum.

#### Which loss supplies the generator gradient?

In **LSGAN** a least-squares penalty replaces the log classification loss. In **WGAN** a real-valued critic $f$ maximizes the difference of mean scores under a Lipschitz constraint. **WGAN-GP** uses a soft penalty at random interpolations $\hat x$ between real and generated samples, with strength $\lambda$.

$$
\max_f\ E_x f(x)-E_z f(G(z))-\lambda E_{\hat x}(\|\nabla_{\hat x} f(\hat x)\|_2-1)^2.\tag{3}
$$

A **cGAN** supplies a condition to both players. **Pix2Pix** combines conditional discrimination with a paired reconstruction loss. **CycleGAN** learns unpaired maps $F,G$ and penalizes discrepancies such as $\|F(G(x))-x\|_1$. A reversible mapping alone need not preserve semantic identity.

**DCGAN** uses convolutional networks. **ProGAN** grows resolution during training. **StyleGAN** controls synthesis by layer, **v2** modulates and demodulates weights, and **v3** addresses aliasing. **BigGAN** scales class-conditional generation. **GigaGAN** targets text conditioning. **3D-GAN** models volumetric shapes. A video GAN must also judge temporal coherence, since a plausible frame may contradict its neighbors.

## 3. A worked example

Find entry $(1,1)$ of **Combined masses** by pairing the first row of **Real and fake masses** with the first column of **Ones**. Predict the output shape first.

![Real and fake masses times Ones gives Combined masses.](../diagrams/matrix/43_gans.svg)

$$
\begin{bmatrix}4/5&1/5\\1/5&4/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}1\\1\end{bmatrix}\tag{4}
$$

The first entry is $(4/5)(1) + (1/5)(1)=1$. Columns contain real and generated masses. Dividing the first column by the combined mass gives optimal scores .8 and .2.

## 4. Why can the original generator objective saturate?

For discriminator logit $a$, differentiating $\log(1-\sigma(a))$ gives $-\sigma(a)$. It approaches zero on obvious fakes. Differentiating $-\log\sigma(a)$ gives $\sigma(a)-1$, whose magnitude remains near one there.

### What is the value of a balanced adversarial game?

Take equal real and generated distributions. At each occupied point the best classifier predicts one half. Substitute into the minimax objective.

$$
V(G,D^*)=\log(1/2)+\log(1/2)=-\log4.\tag{5}
$$

A weak discriminator can also output one half on mismatched distributions. The observed value alone cannot establish convergence.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Critic updates | relative training speed | weak feedback | overfit discriminator |

**Strength.** Learns from samples without an explicit density.

**Limitation.** A generator can omit entire modes.

**Time and space.** For batch $B$ and per-example pass costs $C_G,C_D$, one alternating pair costs $O(B(C_G+C_D))$ with activation storage for both models.

## 6. Experiment

Train a two-outcome generator against the analytically optimal discriminator. Compare the saturating and non-saturating losses from a collapsed initialization.

<details>
<summary>Interpret the result</summary>

Hold the discriminator fixed during each generator derivative. The exact finite distribution removes sampling noise.

</details>

## 7. Problem set

1. Why can the original generator objective saturate?
2. Find entry $(1,1)$ of **Combined masses** by pairing the first row of **Real and fake masses** with the first column of **Ones**. Predict the output shape first.
3. Train a two-outcome generator against the analytically optimal discriminator. Compare the saturating and non-saturating losses from a collapsed initialization.

[Work through the calculations](../notebooks/43_gans.ipynb) · [Diffusion and Flow Matching](../notes/44_diffusion.md) · [Variational and Quantized Autoencoders](../notes/40_variational_autoencoders.md)

Further reading · [Research paper · arXiv 1406.2661](https://arxiv.org/abs/1406.2661)
