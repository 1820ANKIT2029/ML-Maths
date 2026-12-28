# 14.1 · Generative AI Foundations

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_foundations.md) · [Lecture](../lectures/01_foundations.md) · [Notebook](../notebooks/01_foundations.ipynb)

## 1. How does a model turn the beginning of a sentence into several possible endings?

A generative model assigns probabilities to possible observations. An autoregressive language model factors a sequence into a series of next-token decisions. This allows it to produce sequences that were never stored as complete answers.

![Generative AI Foundations · During training, targets are shifted one place. The attention mask hides future input positions.](../diagrams/01_foundations.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x_t,V$ | token at position t and vocabulary size |
| $T,d$ | number of prediction positions and hidden width |
| $H$ | T by d matrix of contextual states |
| $W$ | d by V output projection |
| $Y$ | T by V one-hot next-token targets |
| $P$ | T by V predicted probabilities |
| $\tau$ | positive decoding temperature |

$$
p(x_{1:T})=\prod_{t=1}^T p(x_t\mid x_{<t}),\qquad Z=HW,\qquad P=\operatorname{softmax}_{\rm row}(Z)\tag{1}
$$

The probability chain rule needs no independence assumption. The notation $x_{<t}$ means all tokens before t. Row t of H summarizes the prefix before target t, including a start marker. The score matrix Z contains logits. The log of the product turns a sequence likelihood into a sum. Negating and averaging yields the cross-entropy objective.

$$
L=-\frac1T\sum_{t,j}Y_{tj}\log P_{tj},\qquad \nabla_WL=H^\top(P-Y)/T\tag{2}
$$

For each row, negative log probability is log-sum-exp of the logits minus the target logit. Its derivative is predicted probability minus the one-hot target. Multiply by the hidden transpose for the output gradient and subtract a learning rate times that gradient. At decoding time apply softmax to logits divided by temperature.

## 3. A worked example

Multiply **Context states** by **Output weights**. Predict the shape of **Token logits** and work out its first entry.

![Context states times Output weights gives Token logits](../diagrams/matrix/01_foundations.svg)

$$
\begin{bmatrix}1&0\\0.5&0.5\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0&-1\\0&2&-1\end{bmatrix}=\begin{bmatrix}2&0&-1\\1&1&-1\\0&2&-1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(0)=2$. The middle context produces logits (1,1,−1). The first two tokens tie. Each receives probability $1/(2+e^{-2})$, about 0.468. Temperature changes the sharpness while preserving this tie.

## 4. How is a causal attention matrix constructed?

For T rows of queries Q, keys K and values U, let h be the query and key width. Add a mask M containing zero on and below the diagonal and negative infinity above it. Normalize across keys.

$$
A=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt h+M),\qquad H=AU\tag{4}
$$

A is T by T. The forbidden entries receive zero probability and each output row is a convex combination of visible values. The scale controls dot-product variance for approximately independent unit-variance coordinates.

### What does temperature do to relative odds?

Take two logits a and b. Dividing their softmax probabilities cancels the shared denominator.

$$
\frac{P_a}{P_b}=\exp((a-b)/\tau),\qquad \mathrm{perplexity}=\exp(L)\tag{5}
$$

A gap of two produces odds of about 7.39 at temperature one and 54.6 at temperature one half. Perplexity on the right uses natural-log loss evaluated on reference tokens, independent of the sampling experiment.

**Does a low perplexity prove an answer is true?**

No. Perplexity measures predictive fit to reference tokens under a chosen tokenization. Check factual claims against evidence independently.

### Which variance does scaling stabilize?

For a query and a key, assume the pairs $(q_i,k_i)$ are independent across coordinates, with independent centered unit-variance components inside each pair. Then $E[q_i k_i]=0$ and $E[q_i^2k_i^2]=1$. Summing $h$ products gives variance $h$, so dividing by $\sqrt h$ gives unit variance. Learned features can violate these assumptions. For a masked row at least one finite visible logit is needed so the softmax denominator is positive. Temperature scaling assumes $\tau>0$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Temperature | relative spread of logits | repetitive choices | weak options become likely |
| Nucleus mass | cumulative probability retained | excludes useful alternatives | retains long-tail noise |

**Strengths**

- Supports variable-length answers.
- Training shares parameters across positions.

**Limitations**

- Generation errors can accumulate.
- Likelihood alone does not measure factual accuracy.

**Time and space.** A dense attention head with width d takes $O(T^2d)$ mixing work and $O(T^2)$ explicit attention storage. The output projection costs $O(TdV)$ for training and $O(dV)$ per new position. Cached attention reads $O(Td)$ values per step.

| Concept | How it works and what to check |
|---|---|
| **1. Generative objectives** | Learn a distribution over data or outputs conditioned on an input. Classification instead models a fixed label space. |
| **2. Tokenization** | Split text into vocabulary units. A rare word can consume several positions. |
| **3. Embeddings and position** | Map each token to a vector and supply position information so ordering is represented. |
| **4. Transformer blocks** | Attention mixes positions. Feed-forward layers transform each row, with residual paths and normalization supporting optimization. |
| **5. Pretraining and adaptation** | Next-token training learns patterns. Supervised adaptation changes weights using demonstrations, while prompting changes context. |
| **6. Decoding** | Greedy decoding takes the largest score. Top-k and nucleus sampling restrict the set before drawing a token. |
| **7. Model families** | Autoregressive generators factor sequences. Diffusion generators learn repeated denoising steps, often in a compressed representation. |

## 6. Experiment

### Engineering case

Suppose an answer ends with either a date or an end marker. If their probabilities are 0.6 and 0.4, the most likely first step is a date. Suppose the best complete continuation after that date has conditional probability 0.5. The corresponding path now has probability 0.3, below the immediate stop at 0.4. Greedy token decisions need not find the most likely complete sequence.

### Lab

Build a causal attention head and fit only its output projection to a repeating token sequence. Explore temperature on a held-out prefix.

Every attention row must sum to one. Changing the final input must leave earlier states unchanged. Check that the output-layer training loss falls.

## 7. Problems for review

**1. Why subtract the largest score before exponentiation?**

<details>
<summary>Worked solution</summary>

A common shift cancels between numerator and denominator. It keeps the largest exponential at one and avoids overflow.

</details>

**2. Replace the causal mask with zeros. Why might training loss become misleading?**

<details>
<summary>Worked solution</summary>

Future tokens can now enter the state that predicts them. A generator at deployment cannot access those future tokens.

</details>

[Open the problem set](../notebooks/01_foundations.ipynb) · [Prompt Engineering](../notes/03_prompt_engineering.md) · [Embeddings and Semantic Search](../notes/04_semantic_search.md) · [Multimodal Generative AI](../notes/07_multimodal_genai.md)

Further reading · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) · [Diffusion models](https://arxiv.org/abs/2006.11239)
