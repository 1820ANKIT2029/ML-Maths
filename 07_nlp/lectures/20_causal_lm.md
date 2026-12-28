# 07.3b · Causal Language Modeling

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/20_causal_lm.md) · [Lecture](../lectures/20_causal_lm.md) · [Notebook](../notebooks/20_causal_lm.ipynb)

**Syllabus coverage.** CLM

## 1. How can all next-token predictions be trained in parallel?

A causal model predicts each next word from the available prefix. Training supplies every prefix at once. At generation time the model must first choose the token that extends the prefix.

![shift targets → mask future keys → normalize logits → predict next ID](../diagrams/20_causal_lm.svg)

Pair each prefix with the following token. Hide later keys before softmax, gather target probabilities and average their negative logs over valid predictions.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $x_t$ | token t among T tokens |
| $Q,K$ | T by d queries and keys |
| $M$ | causal score mask |
| $Z$ | T by V logits |
| $p_t$ | next distribution |
| $A$ | T by T causal attention matrix |
| $L$ | mean negative log probability |
| $\mathrm{PPL}$ | perplexity |

$$
p(x_{1:T})=\prod_t p(x_t\mid x_{<t}),\qquad A=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt d+M)\tag{1}
$$

Use zero mask entries through the diagonal and negative infinity to its right. Row $t$ sees token $t$ and predicts $t+1$. Taking negative logs converts the product into a sum. Condition on the first token below.

$$
p_t=\operatorname{softmax}(Z_t),\qquad L=-\frac1{T-1}\sum_{t=1}^{T-1}\log p_t(x_{t+1}),\quad \mathrm{PPL}=e^L\tag{2}
$$

Perplexity is the reciprocal geometric mean probability of observed continuations. Compare it only on equivalent tokenizations and evaluation masks.

## 3. A worked example

Use **Causal mix** as the left matrix and **Values** as the right. Predict the shape of **Context** and compute the top-left entry.

![Causal mix times Values gives Context](../diagrams/matrix/20_causal_lm.svg)

$$
\begin{bmatrix}1&0&0\\1/2&1/2&0\\1/5&3/10&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\\8\end{bmatrix}=\begin{bmatrix}2\\3\\28/5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(4) + (0)(8)=2$. The second output is three. No change to the final value can change that prefix.

## 4. Can zeroing future weights after softmax leak data?

Yes. The denominator still contains future logits. Remove them before normalizing or renormalize over valid keys.

### How should documents of different lengths be combined?

One scored token with loss zero and three with loss two give mean token loss $(0+6)/4=1.5$. Averaging the two document means gives one. Corpus perplexity uses $e^{1.5}$ for this token-weighted convention.

### What is one extra token of history worth?

Use a vocabulary of three IDs. Draw the first two tokens independently and uniformly for each document. The remaining tokens follow

$$
x_{t+1}=(x_{t-1}+x_t+\varepsilon_t)\bmod 3,\qquad
\big(P(\varepsilon_t=j)\big)_{j=0}^2=(0.9,0.05,0.05).\tag{4}
$$

Each noise draw is independent of the past. Suppose the pair $(x_{t-1},x_t)$ is uniform over its nine possible values. Given $x_t=j$, the unobserved token $x_{t-1}$ is uniform. For any desired next token $k$,

$$
P(x_{t+1}=k\mid x_t=j)
=\frac13\sum_{i=0}^2 P(\varepsilon_t=(k-i-j)\bmod 3)=\frac13.
$$

The sum visits each noise outcome once. So $(x_t,x_{t+1})$ is uniform too. By induction, every adjacent pair is uniform. An ideal bigram model scores $\log 3\approx1.099$ nats per token. Knowing both preceding IDs reduces the optimal expected loss to $-0.9\log 0.9-2(0.05)\log 0.05\approx0.394$ nats. The difference measures information that the current ID alone cannot supply.

### How do we estimate both predictors?

Count transitions from ID $j$ to $k$ in the training documents, skipping each document's first transition so both predictors see the same targets. Add one count per outcome to avoid zero probabilities on unseen transitions. Maximizing $\sum_k (N_{jk}+1)\log p_{jk}$ under $\sum_k p_{jk}=1$ gives $(N_{jk}+1)/p_{jk}=\lambda_j$. Summing $p_{jk}=(N_{jk}+1)/\lambda_j$ yields $\lambda_j=\sum_k N_{jk}+3$.

For a differentiable alternative, concatenate the two one-hot vectors for $x_{t-1},x_t$ into one row. Stack $m$ rows into $X\in\mathbb R^{m\times6}$ and encode $x_{t+1}$ in the corresponding row of $Y\in\mathbb R^{m\times3}$. Use a hidden layer of width $d_h$.

$$
H=\tanh(XW+\mathbf1 b^\top),\qquad Z=HU+\mathbf1 c^\top,
\quad W\in\mathbb R^{6\times d_h},\quad U\in\mathbb R^{d_h\times3}.\tag{5}
$$

For one row, the loss is $\log\sum_k\exp z_k-\sum_k y_k z_k$. The first term has derivative $\operatorname{softmax}(z)$, and the second contributes $-y$. Averaging over rows, then passing through the linear readout and the elementwise tanh derivative gives

$$
D=\frac{\operatorname{softmax}_{\rm row}(Z)-Y}{m},\qquad
E=(DU^\top)\odot(1-H\odot H).\tag{6}
$$

Every hidden feature contributes its value times the corresponding score derivative to the readout gradient. Each bias contributes with weight one on every row. Apply the same reasoning to the first layer.

$$
\nabla_U L=H^\top D,\qquad \nabla_c L=D^\top\mathbf1,\qquad
\nabla_W L=X^\top E,\qquad \nabla_b L=E^\top\mathbf1.\tag{7}
$$

This finite-context model enforces causality through its inputs. The attention model in (1) enforces it through the mask. Both should pass the same test with fixed weights. Replacing a document's suffix must leave the full distribution at each preceding position unchanged, even if the replacement changes the token being scored.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Context length | visible history | lost references | costly attention |

**Strength.** The chain rule defines a normalized sequence model for fixed length.

**Assumptions and limitations.** Padding and prompt-only rows may need loss masks.

**Time and space.** Dense attention costs $O(T^2d)$ work with $O(T^2)$ explicit scores per head.

## 6. Experiment

Change only the last logit and compare two implementations of masking at the first position.

Then fit the smoothed bigram and the two-token network in the [notebook](../notebooks/20_causal_lm.ipynb). Verify the network gradient with a directional derivative and test every prefix of several validation documents. Select a checkpoint on validation loss. Compare held-out log loss on positions 3 through 24 of fresh documents.

<details>
<summary>Interpret the diagnostic</summary>

The correct first weight is one for every future logit. For the learning experiment, compare each held-out loss with its population reference in (4). Sampling variation can put a finite test score below the population optimum. The two predictors have different context lengths and different parameterizations.

</details>

## 7. Problem set

1. Replace addition modulo three in (4) by multiplication modulo three. Condition on a current token of zero. Does the induction still work? Which part fails first?
2. Build a count model indexed by both preceding IDs and use the same smoothing as the bigram. Compare all three models on identical windows across different training sizes. Which comparison isolates the value of extra context?
3. Construct an off-by-one feature slice that inadvertently includes the target in its inputs. Design a suffix perturbation that catches this bug before any optimization. Explain why matching only the most likely token can miss the failure.

[Open the problem set](../notebooks/20_causal_lm.ipynb) · [Masked Language Modeling](../notes/19_masked_lm.md) · [Text Generation](../notes/52_text_generation.md)

Further reading · [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
