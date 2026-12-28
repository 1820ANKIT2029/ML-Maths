# 15.3 · Adaptation and Fine-tuning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/03_adaptation.md) · [Lecture](../lectures/03_adaptation.md) · [Notebook](../notebooks/03_adaptation.ipynb)

## 1. How can we teach a model new behavior without updating all its weights?

Fine-tuning changes a pretrained model using examples of a desired behavior. Supervised training rewards target responses. Preference training favors one response over another. Low-rank adaptation limits which weights can change and can be used with either objective.

1. Split examples by task or source and establish a frozen baseline.
2. Choose trainable parameters separately from the supervision objective.
3. Update on training examples and assess target behavior and retained skills.

~~~text
                            frozen
                   +------ W0 [d x h] ------+
                   |                         v
X [n x d] ---------+                         + --> output [n x h]
                   |                         ^
                   +--> A [d x r] --> B [r x h] --> scale
                         trainable low-rank branch
~~~

![Adaptation and Fine-tuning · Adapter rank controls the allowed weight changes. The training objective controls which changes are rewarded.](../diagrams/03_adaptation.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d input matrix |
| $W_0$ | frozen d by h projection |
| $A,B$ | trainable factors of shapes d by r and r by h |
| $r,\alpha$ | positive adapter rank and scale parameter |
| $s$ | multiplier equal to alpha divided by r |
| $G$ | n by h loss gradient with respect to output Z |

$$
Z=XW_0+sXAB,\quad s=\alpha/r,\quad \operatorname{rank}(sAB)\le r,\qquad L_{\rm SFT}=-\frac1N\sum_{t\in\mathcal T}\log\pi_\theta(y_t\mid x,y_{<t})\tag{1}
$$

In supervised fine-tuning (SFT), x is the instruction, y is its demonstration, and the policy $\pi_\theta$ gives token probabilities. The set of response positions $\mathcal T$ has size N. Freeze the original projection. Given the upstream gradient $G$, apply the product rule to the trainable branch.

$$
dZ=sX(dA)B+sXA(dB).
$$

The loss differential is the sum of entrywise products $\operatorname{tr}(G^\top dZ)$. Cyclically permute each trace until the changing matrix is last.

$$
dL=s\operatorname{tr}(BG^\top X\,dA)+s\operatorname{tr}(G^\top XA\,dB).
$$

In each term, the matrix to the left of the differential is the transpose of that factor's gradient. This gives

$$
\nabla_B L=s(XA)^\top G,\qquad \nabla_A L=sX^\top GB^\top\tag{2}
$$

The right factor receives a gradient through the features $XA$. The left factor receives one through $B^\top$. Evaluate both gradients at the same old factors before updating either one. With $B=0$ and random $A$, the initial function equals the frozen projection and only $B$ can receive a nonzero gradient.

## 3. A worked example

Multiply **Left factor** by **Right factor**. Predict the shape of **Weight change at unit scale** and work out its first entry.

![Left factor times Right factor gives Weight change at unit scale](../diagrams/matrix/03_adaptation.svg)

$$
\begin{bmatrix}1\\2\\-1\end{bmatrix}\quad\times\quad\begin{bmatrix}0.5&-1\end{bmatrix}=\begin{bmatrix}0.5&-1\\1&-2\\-0.5&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0.5)=0.5$. The update has three rows but each is a multiple of the first, so its rank is one. It uses five stored factor entries versus six dense entries. Savings become substantial for large projections and small r.

## 4. What does direct preference optimization compare?

For a fixed prompt let $y^+$ and $y^-$ be preferred and rejected responses. Define $r_\theta(y)=\log\pi_\theta(y\mid x)-\log\pi_{\rm ref}(y\mid x)$ using a fixed reference policy. Each sequence log probability sums response-token log probabilities.

$$
z=\beta[r_\theta(y^+)-r_\theta(y^-)],\quad L_{\rm DPO}=-\log\sigma(z),\qquad \frac{\partial L_{\rm DPO}}{\partial z}=\sigma(z)-1\tag{4}
$$

The sigmoid $\sigma(z)=1/(1+e^{-z})$ maps the reference-relative margin to a pair probability. At the reference policy the loss is log two. Increasing the margin reduces the loss, with diminishing gradient on easy pairs.

### What does clipping in proximal policy optimization actually do?

For a sampled action let $u=\pi_\theta(a\mid s)/\pi_{\rm old}(a\mid s)$ be its probability ratio to the rollout policy, and let g denote the estimated advantage. Maximize the following surrogate averaged over sampled actions, with positive clipping width epsilon.

$$
J_{\rm clip}=\mathbb E[\min(ug,\operatorname{clip}(u,1-\epsilon,1+\epsilon)g)]\tag{5}
$$

With g positive and epsilon 0.2, increasing u from 1.2 to 1.5 gives no extra surrogate benefit. For negative g, the lower boundary matters instead. Clipping is not a hard bound on policy divergence. The rollout policy used in u plays a different role from a fixed reference for a KL penalty.

**Are LoRA and direct preference optimization competing choices?**

They control different things. LoRA constrains which parameters move. DPO defines a preference objective. A LoRA adapter can be trained with DPO.

### Check the signs of the preference updates

For positive reference and policy probabilities, $-\log\sigma(z)=\log(1+e^{-z})$ has derivative $-1/(1+e^z)=\sigma(z)-1$. The chain rule then multiplies the difference of preferred and rejected log-probability gradients by $\beta(\sigma(z)-1)$ for fixed reference and $\beta>0$.

For $g>0$ the clipped objective per observation is $g\min(u,1+\epsilon)$. For $g<0$ multiplication reverses the ordering inside the minimum, giving $g\max(u,1-\epsilon)$. At zero advantage the objective is zero for every ratio. These are statements about a sampled surrogate.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Rank r | capacity of the update | cannot express needed changes | extra optimizer memory |
| Preference scale beta | reference-relative margin scaling | weak gradient near a tie | rapid saturation on easy pairs |

**Strengths**

- Adapters can be stored per task.
- Pairwise labels can express preferences difficult to write as ideal answers.

**Limitations**

- Low rank may restrict adaptation.
- Noisy preferences can reward spurious features such as verbosity.

**Time and space.** The unmerged branch adds $O(nr(d+h))$ work and $r(d+h)$ trainable entries. The base projection still costs $O(ndh)$. A merged dense projection has no separate adapter pass.

| Concept | How it works and what to check |
|---|---|
| **1. Continued pretraining** | Use a domain corpus and the causal next-token objective to adapt language patterns. |
| **2. Instruction formatting** | Keep conversation roles, delimiters and end markers consistent across training and inference. |
| **3. Supervised fine-tuning (SFT)** | Train against demonstrations using teacher-forced next-token likelihood. |
| **4. Response masking** | Select which response tokens contribute to loss while retaining the instruction as context. |
| **5. Full fine-tuning** | Update all eligible model parameters and budget for optimizer state and activations. |
| **6. Parameter-efficient fine-tuning (PEFT)** | Freeze most base parameters and optimize a small family of adjustments. |
| **7. Bottleneck adapters** | Insert learned down-projection, nonlinearity and up-projection branches within the network. |
| **8. Soft prompts and prefixes** | Learn continuous input vectors or attention prefixes with the base weights frozen. |
| **9. LoRA** | Learn a low-rank change to selected dense projections and inspect its rank and scale. |
| **10. QLoRA** | Backpropagate through a frozen quantized base into LoRA factors. NF4 and double quantization reduce base storage. |
| **11. Preference collection** | Pair responses to the same prompt and record consistent human judgments or explicit ties. |
| **12. Reward modeling** | Fit a scalar score whose pairwise differences predict preferences. |
| **13. RLHF** | Use feedback to shape the policy, often through a learned reward and a penalty for excessive reference drift. |
| **14. PPO** | Use a clipped policy-ratio surrogate to limit the benefit of large changes on sampled trajectories. |
| **15. DPO** | Train directly on chosen and rejected responses relative to a frozen reference policy. |
| **16. Retention tests** | Evaluate original capabilities, safety and unseen prompt families after adaptation. |

## 6. Experiment

### Engineering case

A support team wants concise answers that use the current refund policy. Put changing policy facts in a versioned evidence source. Use demonstrations to teach style and citation format. Compare a frozen baseline, a low-rank adapter and a preference-trained variant on the same unseen cases. Track factual support separately from tone.

### Lab

In the synthetic regression lab the target is a noisy matrix $Y$ with $h$ outputs per row. Fit a correction with $s=1$ using the same elementwise mean squared error (MSE) for training and reporting. For $R=Z-Y$, use

$$
L_{\rm MSE}=\frac{\|R\|_F^2}{nh},\qquad G=\frac{2R}{nh}.
$$

Check both factor gradients numerically. Train ranks 1, 2 and 4 for 200 updates on the same rows. Select the rank by validation MSE at the final update and score it against the frozen baseline on a separate test set. The preference experiment uses a different loss and a pair of completions.

### What changes if we average only over rows?

For a single element $R_{ij}$, differentiating $R_{ij}^2/(nh)$ gives $2R_{ij}/(nh)$. If we instead use half the mean squared row norm $\|R\|_F^2/(2n)$, the derivative is $R_{ij}/n$. The ratio is $h/2$, which is three at $h=6$. The gradients point in the same direction, but the second convention takes a step three times as large at the same learning rate. To reproduce a step of size $0.08$ under the row convention, use $0.24$ with elementwise MSE and plain gradient descent.

A check only at initialization can miss a faulty left-factor derivative that also vanishes at $B=0$. Perturb one factor at a time with both factors nonzero, and compare each analytic directional derivative to a centered finite difference of the reported loss.

The initial left-factor gradient is zero. If both factors were zero, neither would learn. The final validation point must match the error of the returned weights. In the preference experiment the loss should fall as the chosen response gains relative probability.

## 7. Problems for review

**1. What storage does QLoRA still need?**

<details>
<summary>Worked solution</summary>

The frozen quantized base, quantization constants, adapters, their optimizer state, activations and temporary computation buffers all occupy memory. Four-bit storage for base weights does not imply four-bit arithmetic throughout.

</details>

**2. Replace the rank-one correction in the lab with $UV^\top$, where both factors have two linearly independent columns. What happens if the adapter rank stays one?**

<details>
<summary>Worked solution</summary>

The update can represent at most one independent direction. Under full-rank input coverage the remaining directions create irreducible approximation error.

</details>

[Open the problem set](../notebooks/03_adaptation.ipynb) · [Training a Causal Language Model](../notes/02_training.md) · [LLM Optimization](../notes/06_optimization.md) · [Evaluation and Reliability](../notes/07_evaluation.md)

Further reading · [InstructGPT · Learning from human feedback](https://arxiv.org/abs/2203.02155) · [LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) · [Proximal policy optimization](https://arxiv.org/abs/1707.06347) · [Direct preference optimization](https://arxiv.org/abs/2305.18290)
