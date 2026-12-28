# 15.2 · Training a Causal Language Model

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_training.md) · [Lecture](../lectures/02_training.md) · [Notebook](../notebooks/02_training.ipynb)

## 1. Why can two batches containing the same examples produce different updates?

A causal language model learns to put probability on the next observed token. Sequences of unequal length supply unequal numbers of targets. Padding, masking and distributed reduction determine which targets contribute to the gradient.

1. Split source documents before tokenization and build shifted targets.
2. Mask inactive positions and accumulate the sum of token losses.
3. Normalize by the global active count, update parameters and save recoverable state.

~~~text
row             1       2       3       4
input          BOS      red     fox     EOS
target         red      fox     EOS     PAD
loss mask       1        1       1       0
                |        |       |
                +--------+-------+---> sum / 3

BOS starts the sequence. EOS ends it. PAD fills space.
~~~

![Training a Causal Language Model · A padding row must have zero loss gradient. A valid end-of-sequence token can remain a target.](../diagrams/02_training.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $H$ | n flattened hidden rows of width d |
| $W$ | d by V output matrix for vocabulary size V |
| $Y,P$ | n by V one-hot targets and probabilities |
| $m,D$ | binary active mask and diagonal mask matrix |
| $N$ | positive number of active tokens |
| $\eta$ | positive learning rate |

$$
P=\operatorname{softmax}_{\rm row}(HW),\quad D=\operatorname{diag}(m),\quad N=\mathbf1^\top m,\quad L=-\frac1N\sum_{i,j}m_iY_{ij}\log P_{ij}\tag{1}
$$

For an active row with logits z and target class y, its loss is $\log\sum_j e^{z_j}-z_y$. Differentiating the first term gives softmax and the second contributes the negative target indicator. Multiply each row by its mask before projecting the errors onto features.

$$
\nabla_W L=\frac1N H^\top D(P-Y),\qquad W^+=W-\eta\nabla_W L\tag{2}
$$

This is the output-layer gradient for ordinary gradient descent. Backpropagation also sends $D(P-Y)W^\top/N$ to the hidden states. A skipped target removes its own loss term but a visible prefix can still influence later active positions through attention.

## 3. A worked example

Multiply **Hidden transpose** by **Masked errors**. Predict the shape of **Gradient sum** and work out its first entry.

![Hidden transpose times Masked errors gives Gradient sum](../diagrams/matrix/02_training.svg)

$$
\begin{bmatrix}1&0&1\\0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-0.2&0.2\\0.4&-0.4\\0&0\end{bmatrix}=\begin{bmatrix}-0.2&0.2\\0.4&-0.4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(-0.2) + (0)(0.4) + (1)(0)=-0.2$. Only two active targets contribute. Divide the product by two to get gradient rows (−0.1,0.1) and (0.2,−0.2). Each row sums to zero because softmax errors conserve total probability.

## 4. What does exact gradient accumulation require?

For worker k let $N_k$ be its active count and $G_k$ its local mean gradient at a shared parameter snapshot. Sum the local numerators and divide once.

$$
G=\frac{\sum_kN_kG_k}{\sum_kN_k}\tag{4}
$$

With a reduction that averages K worker contributions, multiply each local loss sum by K divided by the global count before reduction. When $N_k=0$, the local mean is undefined. Use a zero gradient sum for that worker and avoid computing a local mean. Skip an entirely empty step.

### How does AdamW differ from a fixed gradient step?

For gradient g at update t use exponential averages m and v of g and its elementwise square. Let the decay rates be beta one and beta two, and start from zero. Divide each average by one minus its rate raised to t to obtain bias-corrected values.

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad W^+=(1-\eta\lambda)W-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}\tag{5}
$$

All moment operations are elementwise. Positive epsilon stabilizes the denominator. The decay strength lambda acts directly on weights separately from the adaptive gradient normalization.

**Does averaging worker means always match a token mean?**

Only when active counts agree or the particular gradients happen to cancel the weighting discrepancy. Carry counts explicitly.

### Why divide by one minus a power?

With $m_0=0$ and $0\le\beta_1<1$, expanding the recurrence gives
$$
m_t=(1-\beta_1)\sum_{i=1}^t\beta_1^{t-i}g_i.
$$
The weights sum to $1-\beta_1^t$. If all $g_i$ have common expectation $\mu$, then $E[m_t]=(1-\beta_1^t)\mu$. The identical argument for elementwise squares with $\beta_2$ gives the second correction. Normalization removes the initialization effect. It cannot guarantee an unbiased estimate of a changing current moment or of the ratio in the update.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Learning rate | update magnitude | slow progress | instability or divergence |
| Active tokens per step | gradient averaging | high sampling noise | fewer updates per data pass |

**Strengths**

- Creates supervision from raw sequences.
- Token sums combine across workers and batches.

**Limitations**

- Corpus duplication distorts evaluation.
- Rare large values can destabilize reduced-precision training.

**Time and space.** A dense output layer costs $O(ndV)$ work and $O(nV)$ explicit logits, with $O(dV)$ weights. Last-position inference costs $O(dV)$ beyond the decoder. Training also stores gradients and optimizer state.

| Concept | How it works and what to check |
|---|---|
| **1. Causal language modeling (CLM)** | Use each prefix to predict its next observed token. Shift labels once and verify the first few pairs manually. |
| **2. Data preparation** | Track source permissions, quality, language coverage and provenance before training. |
| **3. Deduplication and splits** | Separate related documents and remove evaluation contamination before constructing fixed-length windows. |
| **4. Tokenization and packing** | Concatenate or pack sequences deliberately. Use boundary-aware attention when independent documents must stay isolated. |
| **5. Masking and reduction** | Exclude padding and unwanted targets while preserving the intended conditioning tokens. |
| **6. AdamW** | Adapt updates using first and second gradient moments and apply decoupled weight decay. |
| **7. Learning-rate schedule** | Warm up cautiously and decay according to the planned update or token budget. |
| **8. Gradient clipping** | Limit the global gradient norm after unscaling and before the parameter update. |
| **9. Mixed precision** | FP16 offers more fraction bits than BF16, while BF16 offers wider exponent range. Keep sensitive reductions in higher precision. |
| **10. Loss scaling** | Scale a loss to protect small FP16 gradients and unscale before clipping. Detect nonfinite values before updating. |
| **11. Data parallelism** | Replicate the model over partitions and combine gradients using consistent normalization. |
| **12. Tensor and pipeline parallelism** | Split large tensor operations across devices or assign consecutive layers to pipeline stages. |
| **13. Sharding and activation checkpointing** | Shard optimizer states, gradients or parameters. Recompute selected forward activations to reduce retained memory. |
| **14. Training checkpoints** | Save model, optimizer, scheduler, precision scaler if used, random state and data cursor. Test restoration on a small run. |

## 6. Experiment

### Engineering case

Two workers process 500 and 50 active targets. Their mean losses are 1 and 3. Averaging workers reports 2. Dividing the total token loss by 550 gives about 1.18. The same weighting matters for gradients. When resuming a run, restore the optimizer, learning-rate schedule, sampling position and random state alongside the parameters.

### Lab

Train a tiny next-token model from a local corpus. Compare pooled gradients with two unequal workers, then inspect held-out loss and masking.

The count-weighted gradient must equal the pooled result. Changing any masked target must leave the objective unchanged.

## 7. Problems for review

**1. Why can a resumed run repeat training data?**

<details>
<summary>Worked solution</summary>

Restoring weights alone does not restore sampler progress. Save the epoch, position and random state together with optimizer state.

</details>

**2. Double the padding length without adding targets. What should happen?**

<details>
<summary>Worked solution</summary>

The objective and gradient should stay fixed. A mean over padded length would incorrectly shrink both.

</details>

[Open the problem set](../notebooks/02_training.ipynb) · [LLM Architecture](../notes/01_architecture.md) · [Adaptation and Fine-tuning](../notes/03_adaptation.md) · [Evaluation and Reliability](../notes/07_evaluation.md)

Further reading · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [Mixed precision training](https://arxiv.org/abs/1710.03740) · [ZeRO · Sharded training states](https://arxiv.org/abs/1910.02054) · [Training compute-optimal language models](https://arxiv.org/abs/2203.15556)
