# 06.4e · Decoder-Only Transformers

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/37_decoders.md) · [Full lecture](../lectures/37_decoders.md) · [Problem set](../notebooks/37_decoders.ipynb)

**Syllabus coverage.** Decoder-Only (GPT/2/3/4, LLaMA 1-3, Mistral 7B, Mixtral, Falcon, Phi 2-4, Gemma 1-2, PaLM 1-2, Qwen 1-2, DeepSeek 1-3, Command R/R+)

## 1. Why can a language model train on many positions at once but generate one token at a time?

A model predicts the next word after each prefix. During training all prefixes are available. During generation the next prefix depends on the model's last choice.

A decoder-only transformer uses causal attention to factor a sequence probability into successive conditional probabilities.

![shifted inputs → causal attention → vocabulary logits → next token](../diagrams/37_decoders.svg)

## 2. Mathematical formulation

Shift the targets by one position and mask future keys. Every training row can now score its next token while seeing only its prefix.

| Symbol | Meaning and shape |
|---|---|
| $x_t$ | token at position t |
| $Q,K,V$ | query key and value rows |
| $M$ | causal mask |
| $d$ | key width |
| $Z$ | output logits |
| $T$ | sequence length |
| $A$ | causal attention weights |

$$
p(x_{1:T})=\prod_{t=1}^T p(x_t\mid x_{<t}),\quad A=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt d+M)\tag{1}
$$

For input token $x_i$ allow keys $j\le i$ and block later keys with negative infinity. Context $AV$ gives logits $Z$. Add a start token or exclude the first prediction consistently.

$$
L=-\frac1{T-1}\sum_{i=1}^{T-1}\log\operatorname{softmax}(Z_i)_{x_{i+1}}\tag{2}
$$

The target shifts one step. Exponentiating mean token loss gives perplexity for that tokenization. Compare perplexities only under compatible tokenization and scoring.

**Key assumptions.** The log-loss average assumes a sequence of at least two tokens with no padding. Mask out padding and unwanted prompt targets in real batches.

#### Compare models by the resource they change

**GPT, GPT-2 and GPT-3** illustrate scaling causal pretraining and conditioning on examples in a prompt. The [GPT-4 report](https://arxiv.org/abs/2303.08774) leaves the detailed architecture undisclosed. Treat the equations here as a teaching model.

**LLaMA 1–3** illustrate pre-normalization, rotary attention and, in selected variants, grouped-query attention. **Mistral 7B** adds sliding windows. **Mixtral** uses sparse experts. **Gemma 1–2** offer a comparison with [Gemma 2](https://arxiv.org/abs/2408.00118) alternating local and global blocks. For $T$ tokens, $g$ key/value heads and head width $d$, a full layer cache holds $2Tgd$ scalars. Reducing $g$ from 32 to 8 quarters that storage.

**Falcon** provides a [web-data case study](https://arxiv.org/abs/2306.01116). **Phi 2–4** illustrate curated and synthetic data for smaller models. **PaLM 1–2** and **Qwen 1–2** allow comparisons of multilingual and coding objectives across training mixtures. Compare per-byte losses when tokenizations differ.

**DeepSeek 1–3** illustrate the transition from dense baselines to [latent key/value compression and sparse experts](https://arxiv.org/abs/2405.04434). **Command R/R+** are useful examples for retrieval-grounded generation. In a grounded task, evaluate whether cited passages actually support the answer in addition to scoring next-token loss.

## 3. A worked example

Find entry $(1,1)$ of **Contexts** by pairing the first row of **Causal weights** with the first column of **Token values**. Predict the output shape first.

![Causal weights times Token values gives Contexts.](../diagrams/matrix/37_decoders.svg)

$$
\begin{bmatrix}1&0&0\\1/2&1/2&0\\1/5&3/10&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\\8\end{bmatrix}=\begin{bmatrix}2\\3\\28/5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(4) + (0)(8)=2$. The contexts are 2, 3 and 5.6. Perturbing the last value cannot change the first two outputs.

## 4. Why is it insufficient to zero future probabilities after softmax without renormalizing?

A future logit still changes the denominator of every allowed weight. Removing it before normalization or renormalizing over allowed entries eliminates this dependency.

### How do token probabilities combine?

Suppose a model gives the three observed target tokens probabilities $1/2,1/4,1/8$. Take the geometric mean before inversion.

$$
p_{\rm seq}=1/64,\qquad \mathrm{PPL}=\exp(-\log(p_{\rm seq})/3)=4.\tag{4}
$$

This equals predicting each observed token with probability $1/4$. Individual token difficulties are hidden by the average.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Context length | visible prefix | missed distant clues | large attention and cache cost |

**Strength.** One objective trains many prefix predictions.

**Limitation.** Generation errors alter future inputs.

**Time and space.** Dense prefill costs $O(T^2d)$ for mixing. One cached step reads $O(Td)$ keys and values per head.

## 6. Experiment

Test prefix invariance after changing a future token. Implement an incorrect post-softmax mask as a control.

<details>
<summary>Interpret the result</summary>

Only the faulty calculation should change the first output. Test the model property, not just the visible zero pattern.

</details>

## 7. Problem set

1. Why is it insufficient to zero future probabilities after softmax without renormalizing?
2. Find entry $(1,1)$ of **Contexts** by pairing the first row of **Causal weights** with the first column of **Token values**. Predict the output shape first.
3. Test prefix invariance after changing a future token. Implement an incorrect post-softmax mask as a control.

[Work through the calculations](../notebooks/37_decoders.ipynb) · [Transformer Building Blocks](../notes/35_transformer_blocks.md) · [Encoder–Decoder Transformers](../notes/38_encoder_decoder.md)

Further reading · [Research paper · arXiv 2303.08774](https://arxiv.org/abs/2303.08774)
