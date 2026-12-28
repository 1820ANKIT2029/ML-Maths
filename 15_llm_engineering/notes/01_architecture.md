# 15.1 · LLM Architecture

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_architecture.md) · [Lecture](../lectures/01_architecture.md) · [Notebook](../notebooks/01_architecture.ipynb)

### 1. The Big Picture (What & Why)

**How can the same token mean different things in different sentences?**

A decoder turns token IDs into vectors and repeatedly mixes each position with its visible past. The word “bank” begins with the same lookup vector in two contexts. Earlier words such as “river” and “savings” change the hidden state used to predict what comes next.

**Real-world analogy.** Read a sentence with a sheet covering everything to the right of your finger. You may reread earlier clues, but the answer you are predicting stays covered.

**Best used for.** Autoregressive text generation, completion and conditional prediction where each output depends on previous tokens.

### 2. How It Works (Intuition & Algorithm)

1. Tokenize the prefix and look up one vector per token.
2. Apply masked attention and a position-wise network with residual updates.
3. Project the final state to vocabulary scores and normalize for prediction.

~~~text
              visible key position
                  1   2   3   4       next target
query at 1        +   .   .   .       token 2
query at 2        +   +   .   .       token 3
query at 3        +   +   +   .       token 4
query at 4        +   +   +   +       token 5

+ allowed attention     . future position masked
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Tokenization** | Subword tokenizers trade vocabulary size against sequence length. Check special tokens and whitespace conventions. |
| **2. Embedding lookup** | Selecting token rows from a vocabulary matrix is equivalent to multiplying by one-hot indicators. |
| **3. Decoder-only factorization** | Predict the next token from each prefix and repeat to generate a sequence. |
| **4. Causal masking** | Exclude future positions before softmax and avoid rows with no permitted key. |
| **5. Scaled dot-product attention** | Use queries to select a normalized mixture of value vectors. |
| **6. Multi-head attention** | Run several projected comparisons and combine their outputs through a learned projection. |
| **7. MQA and GQA** | Multi-query attention shares one key–value head. Grouped-query attention shares one pair of projections within each query group. |
| **8. Rotary positions** | Rotate coordinate pairs at position-dependent frequencies before attention scoring. |
| **9. Residual paths** | Add each sublayer update to the existing state to preserve a direct signal path. |
| **10. Normalization** | LayerNorm centers and rescales. RMSNorm divides by a regularized root mean square and applies learned gains. |
| **11. Gated feed-forward layers** | A learned gate such as SwiGLU modulates another projection before returning to model width. |
| **12. Mixture of experts** | A router sends tokens to selected feed-forward experts. Measure load balance as well as total parameter count. |
| **13. Language modeling head** | Map contextual states to vocabulary logits. Weight tying reuses the embedding table in transposed form. |
| **14. Long-context design** | Compare local windows, sparse connectivity and position scaling using retrieval tests across lengths and evidence positions. |

### 3. Visual / Diagram

![LLM Architecture · The attention mask restricts information flow. Rotary position encoding changes how visible keys are scored.](../diagrams/01_architecture.svg)

The attention mask restricts information flow. Rotary position encoding changes how visible keys are scored.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $T,d,h$ | sequence length, model width and width of one head |
| $X$ | T by d input to a head after normalization |
| $W_Q,W_K,W_V$ | d by h query, key and value projections |
| $Q,K,V$ | T by h projected matrices |
| $M$ | T by T causal mask |
| $A,H$ | attention probabilities and head outputs |

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\quad A=\operatorname{softmax}_{\rm row}\!\left(\frac{QK^\top}{\sqrt h}+M\right),\quad H=AV\tag{1}
$$

The entry at row i and column j compares query i with key j. Set the mask to zero for $j\le i$ and negative infinity otherwise. The row softmax assigns positive mass only to visible keys. With mutually independent, centered, unit-variance query and key coordinates each product has mean zero and variance one. Summing $h$ independent products gives variance $h$, motivating division by its square root. For rotary attention, rotate queries and keys before taking their dot products.

$$
U=R+\operatorname{Concat}(H_1,\ldots,H_a)W_O,\qquad R'=U+\operatorname{FFN}(\operatorname{Norm}(U))\tag{2}
$$

Here R is the residual stream entering the layer, $X=\operatorname{Norm}(R)$, a is the head count and $W_O$ maps the concatenated width $ah$ back to d. The feed-forward network acts separately on each row. After stacking blocks, normalize the last row and project it to vocabulary logits. The next lesson derives the training loss.

#### Worked example

Multiply **Causal weights** by **Value vectors**. Predict the shape of **Mixed states** and work out its first entry.

![Causal weights times Value vectors gives Mixed states](../diagrams/matrix/01_architecture.svg)

$$
\begin{bmatrix}1&0&0\\0.25&0.75&0\\0.2&0.3&0.5\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&4\\2&2\end{bmatrix}=\begin{bmatrix}2&0\\0.5&3\\1.4&2.2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(0) + (0)(2)=2$. The middle output is (0.5,3). Its coefficient on the last value vector is zero. Altering that future vector cannot change the first two outputs.

#### Why does rotary position encoding express relative displacement?

Rotate a two-coordinate query by angle $i\omega$ and its key by $j\omega$. Write $R(\phi)$ for a planar rotation through angle phi. Orthogonality gives $R(\phi)^\top=R(-\phi)$.

$$
(R(i\omega)q)^\top(R(j\omega)k)=q^\top R((j-i)\omega)k\tag{4}
$$

Shifting both positions by the same number leaves this score unchanged for fixed content. Larger heads use multiple coordinate pairs and frequencies.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Head width | features per similarity computation | limited expressiveness | costlier projections |
| Attention window | visible history | loses distant evidence | high memory traffic |

**Strengths**

- Parallel training across positions.
- Different heads can attend to different relationships.

**Limitations**

- Dense attention grows quadratically in sequence length.
- An accepted context length does not ensure accurate use of every position.

**Time and space.** For total head width d, dense attention mixing costs $O(T^2d)$ time and $O(aT^2)$ explicit score storage. Projections cost $O(Td^2)$. One cached decode step uses $O(Td)$ mixing work plus projections.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compute a single attention head with rotary positions, compare full-sequence and prefix-by-prefix outputs, and perturb a future token.

**Sanity check.** Every attention row sums to one. Past outputs must survive the perturbation and the last row of each prefix must reproduce the corresponding full-sequence output.

[Open the problem set](../notebooks/01_architecture.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does a causal mask encode all position information?**

<details>
<summary>Worked solution</summary>

It determines which keys are visible. Explicit position features or relative rotations let the scoring rule distinguish distances between otherwise identical keys.

</details>

**Related topics.** [Training a Causal Language Model](../notes/02_training.md) · [Inference Engineering](../notes/04_inference.md) · [LLM Optimization](../notes/06_optimization.md)

Further reading · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [RoFormer · Rotary position embeddings](https://arxiv.org/abs/2104.09864) · [Grouped-query attention](https://arxiv.org/abs/2305.13245) · [Llama 2](https://arxiv.org/abs/2307.09288)
