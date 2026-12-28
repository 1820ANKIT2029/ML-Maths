# 07.4g · Speculative Decoding

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/37_speculative_decoding.md) · [Lecture](../lectures/37_speculative_decoding.md) · [Notebook](../notebooks/37_speculative_decoding.ipynb)

**Syllabus coverage.** Speculative Decoding

## 1. Why can a fast draft model propose tokens without changing the target distribution?

A draft proposes several tokens. The target evaluates them together. Accept proposals in order until the first rejection, then draw a correction and discard the remaining draft.

![draft distribution → target verification → accept or correct → continue prefix](../diagrams/37_speculative_decoding.svg)

Propose a short block cheaply and ask the target for probabilities at each draft prefix. Check tokens in order and stop at the first rejection. Correct there before drafting from the new prefix.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $p,q$ | target and draft probability columns |
| $a_i$ | acceptance probability |
| $m$ | accepted mass |
| $r$ | residual distribution |
| $i$ | token index in the common vocabulary |

$$
a_i=\min(1,p_i/q_i),\qquad m=\operatorname{diag}(a)q=\min(p,q)\tag{1}
$$

Compute the ratio only for proposed tokens with $q_i>0$. Token $i$ arrives directly with probability $q_i a_i$. The missing mass is $(p_i-q_i)_+$, where the subscript means positive part.

$$
r=\frac{(p-q)_+}{1-\mathbf1^\top m},\qquad m+(1-\mathbf1^\top m)r=p\tag{2}
$$

Since $p_i-m_i=(p_i-q_i)_+$, summing gives residual mass $1-\mathbf1^\top m$. The correction therefore sums to one whenever rejection has positive probability. If acceptance is certain, skip the residual branch. Otherwise the equality proves one-step exactness. After a rejection, discard the remaining draft and condition the next step on the corrected prefix. The one-step result then gives the target conditional probability at every prefix, so the chain rule preserves the sequence law. If all proposals pass, the target can supply a bonus token.

## 3. A worked example

Use **Acceptance map** as the left matrix and **Draft** as the right. Predict the shape of **Accepted mass** and compute the top-left entry.

![Acceptance map times Draft gives Accepted mass](../diagrams/matrix/37_speculative_decoding.svg)

$$
\begin{bmatrix}1/2&0&0\\0&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}3/5\\3/10\\1/10\end{bmatrix}=\begin{bmatrix}3/10\\3/10\\1/10\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(3/5) + (0)(3/10) + (0)(1/10)=3/10$. For target $(0.3,0.4,0.3)$ accepted mass totals 0.7. The correction distribution assigns zero, one third and two thirds.

## 4. How is acceptance related to total variation?

Since $\min(p_i,q_i)=(p_i+q_i-|p_i-q_i|)/2$, total acceptance is $1-\|p-q\|_1/2$.

### How many draft tokens survive on average?

With three proposals and independent conditional acceptance probability 0.8, the expected accepted prefix length is $0.8+0.8^2+0.8^3=1.952$. Later proposals count only when all earlier ones pass. Verification latency still determines speedup.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Draft length | tokens per verification | little parallel gain | wasted rejected work |

**Strength.** The corrected law matches target sampling.

**Assumptions and limitations.** Use the actual sampling distributions and compatible vocabulary. Speed depends on acceptance and hardware.

**Time and space.** Comparing full distributions for $k$ positions costs $O(kV)$ work and storage beyond model evaluation.

## 6. Experiment

Move the draft toward the target and reconstruct the output probability vector at every step.

<details>
<summary>Interpret the diagnostic</summary>

Acceptance reaches one and output error remains at roundoff scale.

</details>

## 7. Problem set

1. How is acceptance related to total variation?
2. Use **Acceptance map** as the left matrix and **Draft** as the right. Predict the shape of **Accepted mass** and compute the top-left entry.
3. Move the draft toward the target and reconstruct the output probability vector at every step.

[Open the problem set](../notebooks/37_speculative_decoding.ipynb) · [Beam Search and Sampling](../notes/38_decoding.md) · [Text Generation](../notes/52_text_generation.md)

Further reading · [Speculative Decoding](https://arxiv.org/abs/2211.17192)
