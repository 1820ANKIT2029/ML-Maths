# 07.4e · Long Context Handling

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/35_long_context.md) · [Lecture](../lectures/35_long_context.md) · [Notebook](../notebooks/35_long_context.ipynb)

**Syllabus coverage.** Long Context Handling (sliding window, hierarchical, RoPE extension)

## 1. How far can information travel when attention has a limited window?

Long documents can overwhelm dense attention. A sliding window restricts direct interactions. A hierarchical encoder summarizes chunks before exchanging information across them. Position scaling changes how a model reads distances.

![long input → local attention → cross-chunk summaries → distant evidence](../diagrams/35_long_context.svg)

Mark where the evidence occurs. Compare local mixing, routing through chunk summaries and position rescaling under a fixed task. Measure whether answers still use distant evidence correctly.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $T$ | sequence length |
| $w$ | causal window including current token |
| $Q,K,V$ | token matrices of width d |
| $M$ | local mask |
| $L$ | number of local layers |
| $R_L$ | maximum receptive field |
| $Y$ | mixed token rows |
| $s$ | position interpolation factor |

$$
Y=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt d+M)V\tag{1}
$$

Set $M_{ij}=0$ when $0\le i-j<w$ and negative infinity otherwise. At depth zero a token reaches only itself. Suppose the latest token can reach all lags from zero through $b$ in $L$ layers. One more full local layer adds every offset $0,\ldots,w-1$, giving all lags through $\min(T-1,b+w-1)$. Induction gives the maximum receptive field below. Earlier tokens have fewer available predecessors. For rotary positions rescale indices by factor $s\ge1$.

$$
R_L=\min(T,1+L(w-1)),\qquad R(i/s)^\top R(j/s)=R((j-i)/s)\tag{2}
$$

The second $R$ denotes a rotation by its argument times a fixed frequency. Position interpolation compresses angles into a familiar range. It neither adds attention edges nor guarantees reliable recall. Test evidence near the beginning, middle and end.

## 3. A worked example

Use **Window mix** as the left matrix and **First signal** as the right. Predict the shape of **After one layer** and compute the top-left entry.

![Window mix times First signal gives After one layer](../diagrams/matrix/35_long_context.svg)

$$
\begin{bmatrix}1&0&0\\1/2&1/2&0\\0&1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\\0\end{bmatrix}=\begin{bmatrix}1\\1/2\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0) + (0)(0)=1$. The third position sees no signal initially. After a second application, it receives 0.25 through position two.

## 4. How many layers span 100 tokens at width ten?

Require $1+9L\ge100$. Eleven layers make a path possible even though its weight may be tiny.

### How much work does chunking save?

For $T=1024$ and 16 equal chunks, full attention has $1024^2$ scores. Local attention plus one global summary per chunk uses $16(64^2)+16^2=65792$ scores before any cross-level fusion. The summary can discard details.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Window size | direct history | lost references | high memory use |

**Strength.** Local mixing bounds per-token work.

**Assumptions and limitations.** Summaries can discard details. Validate with questions whose answers require multiple chunks.

**Time and space.** Sparse window attention costs $O(Twd)$ with $O(Tw)$ scores.

## 6. Experiment

Propagate an impulse through the local matrix and record each position across layers.

<details>
<summary>Interpret the diagnostic</summary>

The last position must remain zero for the first layer and become positive after two.

</details>

## 7. Problem set

1. How many layers span 100 tokens at width ten?
2. Use **Window mix** as the left matrix and **First signal** as the right. Predict the shape of **After one layer** and compute the top-left entry.
3. Propagate an impulse through the local matrix and record each position across layers.

[Open the problem set](../notebooks/35_long_context.ipynb) · [BERT-Based Contextual Embeddings](../notes/18_contextual_embeddings.md) · [Prefix Tuning](../notes/27_prefix_tuning.md)

Further reading · [Position Interpolation](https://arxiv.org/abs/2306.15595)
