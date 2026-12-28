# 09.3d · Time Series Transformers

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/20_temporal_transformers.md) · [Lecture](../lectures/20_temporal_transformers.md) · [Notebook](../notebooks/20_temporal_transformers.ipynb)

### 1. The Big Picture (What & Why)

**What should count as one attention token in a multivariate forecast?**

A transformer mixes information between tokens. Tokens can represent dates, chunks of a series or entire variable histories. Choosing the axis changes both the computation and which relationships are directly compared.

### 2. How It Works (Intuition & Algorithm)

~~~text
Restrict inputs to the issue-time history
     |
     v
Choose time, patch or variable tokens
     |
     v
Attend across the chosen axis and predict H steps
~~~

### 3. Visual / Diagram

![Time Series Transformers · Series and Previous cycle](../diagrams/20_temporal_transformers.svg)

A four-step pattern repeats at a higher level. A patch can represent one complete local shape.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | L past times by C channels |
| $Z$ | N token rows |
| $Q,K,V$ | query key and value projections |
| $d$ | key width |
| $A$ | N by N weights |
| $P,S$ | patch length and stride |

$$
A=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt d),\qquad Y=AV\tag{1}
$$

For a token matrix $Z$ with N rows, learned projections give $Q=ZW_Q$, $K=ZW_K$ and $V=ZW_V$. Each query and key has d coordinates. The N by N score matrix compares every query with each available key. Row softmax exponentiates scores and divides by their row sum, so each row of Y is a weighted mean of value vectors. Time tokens give $N=L$. PatchTST projects consecutive patches independently per channel with shared encoder weights. iTransformer embeds the rows of $X^\top$ as variable tokens. Counting complete patches and dense scores gives

$$
N_p=1+\lfloor(L-P)/S\rfloor,\qquad \text{score counts}=L^2,\quad C N_p^2,\quad C^2\tag{2}
$$

Assume $1\le P\le L$ and $S\ge1$ with no end padding. A zero-based patch start $jS$ is valid exactly when $0\le jS\le L-P$. Counting integers $j$ gives $N_p$. Each of the $C$ channels then contributes its own $N_p\times N_p$ score matrix. Informer selects informative queries with ProbSparse attention. Autoformer decomposes signals and aggregates time delays via autocorrelation. FEDformer uses frequency-domain blocks with decomposition. Direct multi-horizon heads can attend freely within observed history. Autoregressive target tokens require causal masking.

#### Worked example

Multiply **Attention rows** by **Patch values**. Predict the dimensions of **Contexts** and compute its top-left entry.

![Attention rows times Patch values gives Contexts](../diagrams/matrix/20_temporal_transformers.svg)

$$
\begin{bmatrix}3/4&1/4\\1/5&4/5\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&4\end{bmatrix}=\begin{bmatrix}3/2&1\\2/5&16/5\end{bmatrix}\tag{3}
$$

The first entry is $(3/4)(2) + (1/4)(0)=3/2$. The first context is $(1.5,1)$. If the rows represent variables, the identical product instead mixes information across sensors.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Patch length | local aggregation | too many tokens | few patch comparisons |

**Strength.** Token choices expose different useful dependencies.

**Assumptions and limitations.** Large context does not imply useful evidence. Compare against simple linear baselines.

**Time and space.** Dense attention with N tokens takes $O(N^2d)$ work and $O(N^2)$ score space per head at equal widths.

### 6. Practical Checks & Companion Notebook

**Experiment.** Recover the worked attention weights from scores, mask later tokens, then vary lookback length at a fixed sensor count and compare score counts.

**Sanity check.** A longer history expands the temporal grid. The inverted grid stays fixed but its input projection still sees more samples.

[Open the problem set](../notebooks/20_temporal_transformers.ipynb)

### 7. Interview / Exam One-Liners & Connections

**When is inverted attention more expensive?**

<details>
<summary>Worked solution</summary>

If the number of channels exceeds the lookback length then $C^2>L^2$. This compares only the attention scores, excluding projections.

</details>

**Related topics.** [Temporal Convolutional Networks](../notes/18_tcn.md) · [S-Mamba](../notes/26_s_mamba.md)

Further reading · [Informer](https://arxiv.org/abs/2012.07436) · [Autoformer](https://arxiv.org/abs/2106.13008) · [FEDformer](https://arxiv.org/abs/2201.12740) · [PatchTST](https://arxiv.org/abs/2211.14730) · [iTransformer](https://arxiv.org/abs/2310.06625)
