# 14.7 · Multimodal Generative AI

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/07_multimodal_genai.md) · [Lecture](../lectures/07_multimodal_genai.md) · [Notebook](../notebooks/07_multimodal_genai.ipynb)

### 1. The Big Picture (What & Why)

**How can a description guide the generation of a visual representation?**

Multimodal models connect signals such as text, images and audio. An alignment objective can teach a model which signals correspond. A conditional generator uses such information to construct an output, for example by gradually denoising a visual latent vector.

**Real-world analogy.** A sketch artist uses a description to decide what belongs in a scene. A reviewer can later check whether the finished sketch matches those instructions.

**Best used for.** Captioning, visual question answering, cross-modal retrieval and generation conditioned on a description or reference signal.

### 2. How It Works (Intuition & Algorithm)

~~~text
Encode paired signals and preserve their correspondence
      |
      v
Learn alignment or pass conditioning vectors to a generator
      |
      v
Generate an output and check both its content and its match to the input
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Input representation** | Convert images to patches, audio to frames or spectrograms and text to tokens while retaining relevant order. |
| **2. Modality encoders** | Map each input type to features appropriate to its scale and structure. |
| **3. Contrastive alignment** | Increase paired similarities relative to competing samples in both retrieval directions. |
| **4. Projection and fusion** | Project features to compatible dimensions before concatenation or cross-attention. |
| **5. Vision-language generation** | Condition a text decoder on visual features and previous tokens to produce captions or answers. |
| **6. Diffusion training** | Add noise at known levels and regress the sampled noise or a related target. |
| **7. Conditional guidance** | Combine condition-aware and unconditional estimates to control how strongly a description guides sampling. |
| **8. Audio and video** | Preserve temporal relationships and measure synchronization as well as frame-level quality. |
| **9. Multimodal evaluation** | Check attribute adherence, missing details, variation across samples and consistency across modalities. |

### 3. Visual / Diagram

![Multimodal Generative AI · Matching and generation have different objectives. A high match score alone cannot generate a sample.](../diagrams/07_multimodal_genai.svg)

Matching and generation have different objectives. A high match score alone cannot generate a sample.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $U,V$ | n by d unit image and text embeddings with aligned rows |
| $\tau$ | positive contrastive temperature |
| $S$ | n by n scaled similarity matrix |
| $x_0,x_t$ | clean and noisy h-dimensional latent vectors |
| $\bar\alpha_t$ | retained signal power at diffusion step t |
| $c$ | conditioning vector |
| $\epsilon$ | standard Gaussian noise with h coordinates |

$$
S=UV^\top/\tau,\qquad L_{\rm align}=-\frac1{2n}\sum_i\left[\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ij}}}+\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ji}}}\right]\tag{1}
$$

Every diagonal pair is a match. The first term selects its text from an image, and the second selects its image from text. Minimize the average over paired training data. To study conditional generation, take a separate denoiser with parameters theta. Corrupt a clean latent and train it to estimate the sampled noise.

$$
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\qquad L_{\rm noise}=\mathbb E\|\epsilon-\epsilon_\theta(x_t,t,c)\|_2^2\tag{2}
$$

The expectation averages training pairs, noise and time. Update theta against this squared loss. For generation, start from a noise distribution and use a reverse sampler with the condition at every step. Here $x_0$ denotes a clean target and t indexes a noise level. A single clean estimate is useful for studying the model but is only one part of a diffusion sampler.

#### Worked example

Multiply **Image embeddings** by **Text embeddings transposed**. Predict the shape of **Pair similarities** and work out its first entry.

![Image embeddings times Text embeddings transposed gives Pair similarities](../diagrams/matrix/07_multimodal_genai.svg)

$$
\begin{bmatrix}1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0.8&0.6\\0.6&0.8\end{bmatrix}=\begin{bmatrix}0.8&0.6\\0.6&0.8\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0.8) + (0)(0.6)=0.8$. At temperature one each correct pair scores 0.8 against 0.6 for the mismatch. The matching probability in each direction is about 0.55. With temperature 0.1 the same gap yields about 0.88.

#### Why are high-noise clean estimates sensitive to errors?

Let a denote retained signal power strictly between zero and one. Solve the forward equation for the clean vector using estimated noise, then subtract the true vector.

$$
\hat x_0=\frac{x_t-\sqrt{1-a}\hat\epsilon}{\sqrt a},\qquad \hat x_0-x_0=\sqrt{\frac{1-a}{a}}(\epsilon-\hat\epsilon)\tag{4}
$$

At a equal to 0.2 the error magnitude doubles. At 0.8 it halves. A small noise error at the noisiest stage can correspond to a large clean-space error.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Contrastive temperature | separation of candidate probabilities | overconfident on ambiguous matches | weak discrimination |
| Guidance scale | condition influence during sampling | weak prompt adherence | reduced diversity or artifacts |

**Strengths**

- Transfers information between signal types.
- Supports generation constrained by a user input.

**Limitations**

- Noisy pairs can teach spurious associations.
- Fine details may disappear during encoding.

**Time and space.** Given n pairs of width d, full alignment costs $O(n^2d)$ time and $O(n^2)$ score memory. With K reverse steps of cost F each, inference requires about $KF$ work and one step of activation storage when earlier states are discarded.

### 6. Practical Checks & Companion Notebook

**Experiment.** Fit conditional and unconditional linear noise predictors to synthetic two-dimensional visual features. Compare held-out reconstructions and sample from the learned one-step reverse model.

**Sanity check.** Use the same noisy inputs for both predictors. Check the forward equation by recovering the clean latent with the true noise. Text labels are represented by two one-hot condition vectors.

[Open the problem set](../notebooks/07_multimodal_genai.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does a contrastive encoder alone generate an image?**

<details>
<summary>Worked solution</summary>

No. It ranks compatibility. Producing visual samples requires a decoder, a generative distribution or another explicit construction.

</details>

**Related topics.** [Generative AI Foundations](../notes/01_foundations.md) · [Embeddings and Semantic Search](../notes/04_semantic_search.md) · [Generative AI Evaluation](../notes/08_generative_evaluation.md)

Further reading · [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) · [Diffusion models](https://arxiv.org/abs/2006.11239)
