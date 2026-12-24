# 06.5c · Masked Transformer Autoencoders

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/41_masked_autoencoders.md) · [Full lecture](../lectures/41_masked_autoencoders.md) · [Problem set](../notebooks/41_masked_autoencoders.ipynb)

### 1. The Big Picture (What & Why)

**How can a model reconstruct patches it never encoded?**

Hide most of an image and show the remaining pieces at their original coordinates. The model must use context to infer the missing pieces.

Masked autoencoders encode visible patches and train a decoder to reconstruct hidden targets. Related methods differ in the target representation.

### 2. How It Works (Intuition & Algorithm)

Keep a subset of patch rows, encode only those rows, then restore the original ordering with placeholders and predict the missing patches.

~~~text
patch sequence
   |
   +--> select visible rows
   |
   +--> restore positions
   |
   +--> score missing rows
~~~

### 3. Visual / Diagram

![patch sequence → select visible rows → restore positions → score missing rows](../diagrams/41_masked_autoencoders.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | N patch rows |
| $V,M$ | visible and masked row selectors |
| $H$ | visible embeddings |
| $u$ | shared mask token |
| $D$ | decoder |
| $E,Z$ | encoder and restored decoder input |

$$
H=E(VX),\quad Z=V^\top H+M^\top\mathbf1 u^\top\tag{1}
$$

Here $E$ is the encoder. Supply position information to the encoder and decoder. The transpose scatters rows back to their spatial locations. Position information is suppressed in the first equation.

$$
L=\|M[D(Z)-X]\|_F^2/k,\quad k=\text{number of hidden patches}\tag{2}
$$

MAE predicts pixel targets, often normalized within each patch. BEiT predicts discrete visual tokens. BERT uses a related masked-token classification objective on text and typically keeps corrupted positions in the encoder.

**Key assumptions.** The visible and hidden selectors must be disjoint and exhaustive, with at least one hidden target. A missing patch index changes the reconstruction objective.

#### Worked example

Find entry $(1,1)$ of **Visible values** by pairing the first row of **Visible selector** with the first column of **Patch features**. Predict the output shape first.

![Visible selector times Patch features gives Visible values.](../diagrams/matrix/41_masked_autoencoders.svg)

$$
\begin{bmatrix}1&0&0&0\\0&0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\5\\1\\4\end{bmatrix}=\begin{bmatrix}2\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(5) + (0)(1) + (0)(4)=2$. The encoder sees entries 2 and 1. Transpose scattering leaves zeros at positions two and four until mask tokens are inserted.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Mask fraction | context withheld | trivial copying | ambiguous reconstruction |

**Strength.** Encodes fewer tokens during pretraining.

**Limitation.** Good pixel reconstruction may prioritize low-level detail.

**Time and space.** A visible-token encoder uses $O((N-k)^2d)$ mixing work and a full decoder adds its own cost.

### 6. Practical Checks & Companion Notebook

**Experiment.** Construct complementary selector matrices and test perfect scatter when target rows are available. Compare token and pair counts.

**Sanity check.** The identity check uses target values for verification only. Feeding them to the encoder would leak the answers.

[Open the problem set](../notebooks/41_masked_autoencoders.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why can masking save more computation than its fraction suggests?

<details>
<summary>Worked argument</summary>

Keeping fraction $p$ of $N$ patches reduces a global attention score matrix from $N^2$ entries to $p^2 N^2$. At 25 percent visibility the encoder forms one sixteenth as many pairs. Projection and decoder costs scale differently.

</details>

**Related topics.** [Encoder-Only Transformers](../notes/36_encoders.md) · [Modern Vision Models](../notes/22_modern_vision.md)
