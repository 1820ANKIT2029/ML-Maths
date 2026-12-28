# 06.2l · Modern Vision Models

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/22_modern_vision.md) · [Full lecture](../lectures/22_modern_vision.md) · [Problem set](../notebooks/22_modern_vision.ipynb)

### 1. The Big Picture (What & Why)

**What changes when an image becomes a sequence?**

A square image can be split into patches resembling words. Their order matters because the same patches in another arrangement may describe another scene.

Vision Transformers embed patches and mix tokens using attention. Other modern models change the spatial interaction pattern or the training signal.

### 2. How It Works (Intuition & Algorithm)

Flatten equal-sized patches into rows, project them, add their positions and let each query combine information from other patches.

~~~text
patch rows
   |
   +--> embedding and position
   |
   +--> token mixing
   |
   +--> readout
~~~

### 3. Visual / Diagram

![patch rows → embedding and position → token mixing → readout](../diagrams/22_modern_vision.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | N patch rows |
| $E$ | patch projection |
| $P$ | position table |
| $Q,K,V$ | query key and value matrices |
| $d$ | key width |
| $H,Y$ | embedded patches and mixed values |

$$
H=XE+P,\qquad Y=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt d)V\tag{1}
$$

ViT uses global attention on patch embeddings. Swin alternates local and shifted windows to connect regions. ConvNeXt uses a convolutional hierarchy. CLIP aligns images with text, whereas MAE reconstructs masked patches.

$$
N=HW/p^2,\qquad \text{global score entries}=N^2\tag{2}
$$

Here $H,W$ in the count denote image height and width, and $p$ is patch side with exact divisibility. Doubling patch side quarters token count and reduces global score entries by a factor of sixteen.

**Key assumptions.** The token count assumes full nonoverlapping square patches with no extra class token. The contrastive loss assumes a single designated positive per row and column.

#### Architecture and supervision are separate choices

**ViT** mixes patches globally. **[Swin](https://arxiv.org/abs/2103.14030)** shifts local windows between blocks to exchange information across boundaries. **ConvNeXt** keeps convolution as the spatial operator. **MAE** learns to reconstruct masked patches. **CLIP** learns from paired images and text.

Stack $n$ unit-length image and text embeddings into $U,V\in\mathbb R^{n\times d}$. With one matching pair per row and temperature $\tau>0$, the diagonal identifies the correct partner.

$$
S=UV^\top/\tau,\quad L=-\frac1{2n}\sum_{i=1}^n\left(\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ij}}}+\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ji}}}\right).\tag{3}
$$

The two denominators ask opposite retrieval questions. If all similarities tie, both directions assign probability $1/n$, giving loss $\log n$.

#### Worked example

Find entry $(1,1)$ of **Embeddings** by pairing the first row of **Patch rows** with the first column of **Projection**. Predict the output shape first.

![Patch rows times Projection gives Embeddings.](../diagrams/matrix/22_modern_vision.svg)

$$
\begin{bmatrix}1&0&0&1\\0&1&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\0&1\\1&0\end{bmatrix}=\begin{bmatrix}2&0\\0&2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1) + (0)(0) + (0)(0) + (1)(1)=2$. The projection counts brightness along each diagonal of a two-by-two patch. The two patterns have equal mean yet different tokens.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Patch side | spatial granularity | many tokens | lost small objects |

**Strength.** Attention connects distant regions directly.

**Limitation.** Global mixing can be costly.

**Time and space.** For $N$ tokens of width $d$, standard mixing costs $O(N^2d)$ and materialized scores occupy $O(N^2)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Extract patches from a synthetic checkerboard. Verify the projection, then compare global and fixed-window score counts.

**Sanity check.** The window comparison assumes full windows with 16 tokens each. It counts attention pairs only.

[Open the problem set](../notebooks/22_modern_vision.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Can attention infer patch order without positional information?

<details>
<summary>Worked argument</summary>

Permuting rows of all three projected matrices by $R$ changes the score matrix to $R(QK^\top/\sqrt d)R^\top$. Row softmax preserves that permutation and multiplying by $RV$ gives $RY$. Mean pooling then removes the permutation entirely.

</details>

**Related topics.** [Attention Mechanisms](../notes/33_attention.md) · [Masked Transformer Autoencoders](../notes/41_masked_autoencoders.md)
