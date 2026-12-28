# 08.2e · Diffusion-Based Generation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/22_diffusion_generation.md) · [Lecture](../lectures/22_diffusion_generation.md) · [Notebook](../notebooks/22_diffusion_generation.ipynb)

### 1. The Big Picture (What & Why)

**Why can predicting noise teach a model to generate images?**

A diffusion model learns how to remove corruption at many noise levels. At generation time a sampler repeatedly uses this prediction to move a random input toward a plausible image, optionally conditioned on a text description.

### 2. How It Works (Intuition & Algorithm)

~~~text
clean representation
   |
   +--> add controlled noise
   |
   +--> conditional denoiser
   |
   +--> reverse steps
~~~

Draw a noise level and corrupt a training example in one step. Fit a conditional denoiser at that level. At synthesis time start with random noise and apply a sequence of reverse or transport updates.

### 3. Visual / Diagram

![High corruption → Intermediate state → Restored structure](../diagrams/22_diffusion_generation.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X_0$ | batch of clean pixel or latent rows |
| $E$ | independent standard normal noise |
| $\alpha_t$ | retained signal power at step t |
| $\bar\alpha_t$ | product through t |
| $E_\theta$ | noise predictor with parameters theta |
| $c$ | conditioning information |
| $X_t$ | noisy batch at level t |
| $L$ | mean noise prediction objective |
| $\hat X_0$ | estimated clean batch |

$$
X_t=\sqrt{\bar\alpha_t}X_0+\sqrt{1-\bar\alpha_t}\,E,\qquad L=\mathbb E_{X_0,E,t}\|E-E_\theta(X_t,t,c)\|_F^2\tag{1}
$$

For a batch, the squared Frobenius norm sums over rows. Divide by batch size for a per-example average. Start with $\bar\alpha_0=1$ and use $X_t=\sqrt{\alpha_t}X_{t-1}+\sqrt{1-\alpha_t}\,\epsilon_t$ with fresh independent standard Gaussian noise and $0<\alpha_t\le1$. By induction the signal coefficient is $\sqrt{\alpha_t\bar\alpha_{t-1}}$ and the independent Gaussian noise terms add their variances. The cumulative variance is $\alpha_t(1-\bar\alpha_{t-1})+1-\alpha_t=1-\bar\alpha_t$. Rearranging the forward equation gives a clean estimate.

$$
\hat X_0=\frac{X_t-\sqrt{1-\bar\alpha_t}E_\theta(X_t,t,c)}{\sqrt{\bar\alpha_t}}\tag{2}
$$

Subtracting the exact inverse for $\bar\alpha_t>0$ gives $\hat X_0-X_0=-\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}\,(E_\theta-E)$. This is the amplification factor tested below. Stable Diffusion denoises compressed latent representations. Imagen uses text conditioning and a cascade of image generators. [DALL-E 3](https://cdn.openai.com/papers/dall-e-3.pdf) emphasizes descriptive training captions. [FLUX.1 dev](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/README.md) uses a rectified flow transformer. For a simple straight transport path $x(u)=(1-u)z+ux$, regress velocity $x-z$ from the intermediate state and time. This illustrates a different prediction target.

#### Worked example

Use **Clean and noise** as the left matrix and **Mixing coefficients** as the right. Predict the shape of **Noisy entries** and compute the top-left entry.

![Clean and noise times Mixing coefficients gives Noisy entries](../diagrams/matrix/22_diffusion_generation.svg)

$$
\begin{bmatrix}2&-1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}4/5\\3/5\end{bmatrix}=\begin{bmatrix}1\\2\end{bmatrix}\tag{3}
$$

The first entry is $(2)(4/5) + (-1)(3/5)=1$. The noisy entries are one and two. Retained signal power is 0.64. With the true noise, subtract 0.6 times the second column and divide by 0.8 to recover the first.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Guidance scale | conditional extrapolation | weak prompt effect | reduced variation |

**Strength.** A single model can share information across noise levels.

**Assumptions and limitations.** Training and sampling must agree on schedule and parameterization. Very low signal amplifies clean-estimate error.

**Time and space.** With $s$ denoiser calls of cost $C$, sampling takes $O(sC)$ work. Sequential inference can reuse one step's activation memory.

### 6. Practical Checks & Companion Notebook

**Experiment.** Inject fixed-size noise-estimation errors at several signal levels. Compare the recovered sample error with the algebraic amplification factor.

**Sanity check.** The reconstruction error increases as the signal fraction falls. No trained model or downloaded images are needed.

[Open the problem set](../notebooks/22_diffusion_generation.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why is the best squared-loss predictor a conditional mean?**

<details>
<summary>Worked answer</summary>

Given noisy input and condition, write noise as its conditional mean plus a zero-mean residual. Expanding squared error cancels the cross term. The remaining prediction-dependent square is smallest at that mean.

</details>

**Related topics.** [Image Generation and Synthesis](../notes/12_image_synthesis.md) · [Self-Supervised Vision](../notes/21_self_supervised_vision.md)

Further reading · [DDPM](https://arxiv.org/abs/2006.11239) · [Latent Diffusion](https://arxiv.org/abs/2112.10752) · [Imagen](https://arxiv.org/abs/2205.11487) · [Flow Matching](https://arxiv.org/abs/2210.02747)
