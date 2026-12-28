# 07.4h · Beam Search and Sampling

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/38_decoding.md) · [Lecture](../lectures/38_decoding.md) · [Notebook](../notebooks/38_decoding.ipynb)

**Syllabus coverage.** Beam Search & Sampling (top-k, top-p, min-p, temperature)

## 1. What changes when we optimize a sequence instead of drawing a token?

Beam search keeps several high-scoring prefixes. Sampling chooses randomly from a normalized distribution. Temperature and truncation determine which continuations remain plausible.

![logits → temperature → filter or expand → new prefix](../diagrams/38_decoding.svg)

Choose a scoring or sampling objective first. Rescale logits, enforce any grammar restrictions and either sample from a renormalized subset or expand several high-scoring prefixes. Track completed sequences separately.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $z$ | V vocabulary logits |
| $\tau$ | positive temperature |
| $p$ | probabilities |
| $m$ | binary keep mask |
| $b$ | beam log scores |
| $P$ | beam by V next probabilities |
| $q$ | post-filter distribution |
| $S$ | cumulative log scores for all beam extensions |

$$
p=\operatorname{softmax}(z/\tau),\quad q=\frac{\operatorname{diag}(m)p}{m^\top p}\tag{1}
$$

Top-k keeps a fixed count. Top-p keeps the shortest descending prefix whose cumulative probability reaches the threshold. Min-p keeps probabilities at least a fraction of the maximum. Renormalize after filtering. For beam search, append each possible token and add its conditional log probability.

$$
S=b\mathbf1^\top+\log P\tag{2}
$$

Select the best extensions globally and track finished sequences separately. Raw log scores can favor early stopping. Validate any length penalty. Width one reproduces greedy search if only the winning extension survives and decoding stops when that winner ends the sequence. Keeping a separate pool of finished alternatives can change the result.

## 3. A worked example

Use **Keep mask** as the left matrix and **Token probabilities** as the right. Predict the shape of **Kept mass** and compute the top-left entry.

![Keep mask times Token probabilities gives Kept mass](../diagrams/matrix/38_decoding.svg)

$$
\begin{bmatrix}1&0&0\\0&1&0\\0&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\3/10\\1/5\end{bmatrix}=\begin{bmatrix}1/2\\3/10\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/2) + (0)(3/10) + (0)(1/5)=1/2$. Top-p at 0.75 keeps two items. Their mass 0.8 becomes $(0.625,0.375,0)$ after normalization.

## 4. Can greedy search miss the best pair?

A token of probability 0.6 followed by a best transition of 0.5 gives 0.3. A 0.4 alternative followed by 0.9 gives 0.36.

### What happens to odds when temperature halves?

For logits differing by $\Delta$, the odds are $e^{\Delta/\tau}$. At temperature $\tau/2$ they become the square of their former value. A three-to-one preference becomes nine to one before truncation.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Temperature | distribution sharpness | repetition | incoherence |

**Strength.** Filtering can remove a long low-mass tail.

**Assumptions and limitations.** Never discard all valid tokens. Tie-breaking changes cutoff behavior.

**Time and space.** Sorting costs $O(V\log V)$ and $O(V)$ space per prefix. Beam expansion forms a width by vocabulary grid.

## 6. Experiment

Compare the number of surviving tokens for three filters as temperature changes.

<details>
<summary>Interpret the diagnostic</summary>

Top-k is constant. Other counts depend on the distribution shape.

</details>

## 7. Problem set

1. Can greedy search miss the best pair?
2. Use **Keep mask** as the left matrix and **Token probabilities** as the right. Predict the shape of **Kept mass** and compute the top-left entry.
3. Compare the number of surviving tokens for three filters as temperature changes.

[Open the problem set](../notebooks/38_decoding.ipynb) · [Speculative Decoding](../notes/37_speculative_decoding.md) · [Text Generation](../notes/52_text_generation.md)

Further reading · [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)
