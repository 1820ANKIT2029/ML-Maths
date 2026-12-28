# 06.6b · Diffusion and Flow Matching

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/44_diffusion.md) · [Full lecture](../lectures/44_diffusion.md) · [Problem set](../notebooks/44_diffusion.ipynb)

**Syllabus coverage.** Diffusion (DDPM, DDIM, Score-Based/NCSN, LDM/Stable Diffusion, CFG, DALL-E 2/3, Imagen/Muse, DiT, Flow Matching/Rectified Flow, Consistency Models, EDM)

## 1. Can a model learn generation by learning to remove noise?

Blend an observation with independent Gaussian noise until the original structure is nearly invisible. A model trained at many noise levels can estimate how to move back toward likely data.

Diffusion models learn reverse transitions or a related score field. The forward noise schedule gives supervised targets without class labels.

![clean sample → noise at time t → predict noise → reverse transition](../diagrams/44_diffusion.svg)

## 2. Mathematical formulation

Sample a time, corrupt a clean example by the corresponding amount and train a network to recover the noise. Generation repeatedly uses this estimate to remove noise.

| Symbol | Meaning and shape |
|---|---|
| $x_0,x_t$ | clean and noisy columns |
| $\beta_t$ | noise variance |
| $\alpha_t$ | one minus beta |
| $\bar\alpha_t$ | cumulative product of alphas |
| $\epsilon$ | standard normal noise |
| $\epsilon_\theta$ | noise predictor with learned parameters theta |
| $t$ | noise step |

$$
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon\tag{1}
$$

Each forward step multiplies its input by $\sqrt{\alpha_t}$ and adds independent noise with variance $\beta_t$. Variances add, giving $\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t$. This permits sampling any training time directly.

$$
L=E_{x_0,t,\epsilon}\|\epsilon-\epsilon_\theta(x_t,t)\|^2,\quad \hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon_\theta}{\sqrt{\bar\alpha_t}}\tag{2}
$$

Write $m=E[\epsilon\mid x_t,t]$. For a prediction $a$ determined by $(x_t,t)$, the conditional mean of $\|\epsilon-a\|^2$ equals $E[\|\epsilon-m\|^2\mid x_t,t]+\|m-a\|^2$ because the cross term has mean zero. Thus $m$ minimizes the loss. Subtract the predicted noise and undo the signal attenuation to estimate the clean sample. At very low signal levels this inversion amplifies prediction errors.

**Key assumptions.** The direct forward sample uses independent Gaussian increments with noise variances strictly between zero and one. Keep the training and sampling parameterizations consistent.

#### Denoising, sampling and transport

A **DDPM** learns a stochastic reverse chain. A **DDIM** sampler can take deterministic steps. For an earlier time $s<t$, the zero-stochasticity update uses the same estimated noise in both terms.

$$
x_s=\sqrt{\bar\alpha_s}\hat x_0+\sqrt{1-\bar\alpha_s}\,\epsilon_\theta(x_t,t).\tag{3}
$$

**NCSN** learns scores at several noise scales. **EDM** separates choices of noise levels, network preconditioning and numerical solver. **Consistency models** learn to map points on the same probability-flow trajectory to a common endpoint.

**LDM / Stable Diffusion** move the denoising problem into a compressed latent space. **DiT** uses a transformer denoiser. Classifier-free guidance (CFG) evaluates conditional and unconditional predictions $e_c,e_u$ and uses $e_u+w(e_c-e_u)$. At $w=1$ it recovers ordinary conditional prediction. Larger $w$ extrapolates.

**[DALL-E 2](https://arxiv.org/abs/2204.06125)** uses a prior over image embeddings and a decoder. **DALL-E 3** emphasizes detailed recaptioning. **[Imagen](https://arxiv.org/abs/2205.11487)** combines text embeddings with cascaded diffusion. **[Muse](https://arxiv.org/abs/2301.00704)** predicts masked discrete image tokens in parallel, a different conditional generation objective.

In **[flow matching](https://arxiv.org/abs/2210.02747)** fit a velocity field. For a straight path from noise $z$ to data $x$ at time $u\in[0,1]$, differentiate the interpolation to get the target.

$$
x(u)=(1-u)z+ux,\qquad L_{\rm vel}=E\|v_\theta(x(u),u)-(x-z)\|^2.\tag{4}
$$

Rectified flow uses such straight interpolants. Repeating training with pairs obtained from a learned flow can straighten the resulting trajectories. The learned velocity averages over pairs consistent with its input.

## 3. A worked example

Find entry $(1,1)$ of **Noisy sample** by pairing the first row of **Signal and noise** with the first column of **Mixing weights**. Predict the output shape first.

![Signal and noise times Mixing weights gives Noisy sample.](../diagrams/matrix/44_diffusion.svg)

$$
\begin{bmatrix}2&-1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}4/5\\3/5\end{bmatrix}=\begin{bmatrix}1\\2\end{bmatrix}\tag{5}
$$

The first entry is $(2)(4/5) + (-1)(3/5)=1$. With cumulative signal fraction .64, the coefficients have squared sum one. The noisy sample is $(1,2)$. Exact noise removal recovers $(2,1)$.

## 4. How is noise prediction connected to a score?

The conditional Gaussian log-density derivative in $x_t$ is $-\epsilon/\sqrt{1-\bar\alpha_t}$. Differentiate the marginal density by integrating over clean samples. For fixed $t$ with nonzero noise, differentiation under the integral is justified by the bounded Gaussian derivative. Dividing by $p_t(x_t)>0$ turns each weight $p(x_t\mid x_0)p(x_0)$ into $p(x_0\mid x_t)$. Thus $\nabla_{x_t}\log p_t(x_t)=-E[\epsilon\mid x_t,t]/\sqrt{1-\bar\alpha_t}$.

### How does denoising amplify errors?

Let predicted noise equal the true noise plus error $e$. Substitute into the estimate of $x_0$ and simplify.

$$
\hat x_0-x_0=-\sqrt{\frac{1-\bar\alpha_t}{\bar\alpha_t}}\,e.\tag{6}
$$

At cumulative signal power $0.01$, the amplification is $\sqrt{99}$. Equal noise prediction errors imply very different clean-image errors at different times.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Noise schedule | signal decay | end still contains structure | early information loss |

**Strength.** Known corruption gives exact training pairs.

**Limitation.** Generation may require many evaluations.

**Time and space.** Training uses one sampled time per example. Sampling with $S$ steps costs $O(SC)$ for denoiser cost $C$ and can reuse state memory.

## 6. Experiment

Train a scalar linear noise predictor at each signal level for Gaussian data. Compare validation error against the exact conditional variance.

<details>
<summary>Interpret the result</summary>

For independent unit Gaussians the noisy input has unit variance. Write $b=\sqrt{1-\bar\alpha_t}$. The covariance of noise with $x_t$ is $b$, so the residual $\epsilon-bx_t$ is uncorrelated with $x_t$ and hence independent by joint Gaussianity. Its variance $1-b^2=\bar\alpha_t$ is the minimum MSE, attained by predicting $bx_t$.

</details>

## 7. Problem set

1. How is noise prediction connected to a score?
2. Find entry $(1,1)$ of **Noisy sample** by pairing the first row of **Signal and noise** with the first column of **Mixing weights**. Predict the output shape first.
3. Train a scalar linear noise predictor at each signal level for Gaussian data. Compare validation error against the exact conditional variance.

[Work through the calculations](../notebooks/44_diffusion.ipynb) · [Generative Adversarial Networks](../notes/43_gans.md) · [Likelihood, Flows and Autoregressive Models](../notes/45_generative_models.md)

Further reading · [Research paper · arXiv 2006.11239](https://arxiv.org/abs/2006.11239)
