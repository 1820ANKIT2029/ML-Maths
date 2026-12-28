# 09.3d · Time Series Transformers

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/20_temporal_transformers.md) · [Lecture](../lectures/20_temporal_transformers.md) · [Notebook](../notebooks/20_temporal_transformers.ipynb)

**Syllabus coverage.** Transformers (Informer, Autoformer, FEDformer, PatchTST, iTransformer)

## 1. What should count as one attention token in a multivariate forecast?

A transformer mixes information between tokens. Tokens can represent dates, chunks of a series or entire variable histories. Choosing the axis changes both the computation and which relationships are directly compared.

![Time Series Transformers · Series and Previous cycle](../diagrams/20_temporal_transformers.svg)

A four-step pattern repeats at a higher level. A patch can represent one complete local shape.

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Attention rows** by **Patch values**. Predict the dimensions of **Contexts** and compute its top-left entry.

![Attention rows times Patch values gives Contexts](../diagrams/matrix/20_temporal_transformers.svg)

$$
\begin{bmatrix}3/4&1/4\\1/5&4/5\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&4\end{bmatrix}=\begin{bmatrix}3/2&1\\2/5&16/5\end{bmatrix}\tag{3}
$$

The first entry is $(3/4)(2) + (1/4)(0)=3/2$. The first context is $(1.5,1)$. If the rows represent variables, the identical product instead mixes information across sensors.

### How does one attention row learn to select a token?

For one query with two scaled scores, divide both softmax numerator and denominator by the exponential of the second score. Let the value vectors be $v_1,v_2$.

$$
a_1=\frac{1}{1+\exp(s_2-s_1)},\qquad y=v_2+a_1(v_1-v_2)\tag{4}
$$

A score gap of $\log 3$ gives weights 0.75 and 0.25. Adding the same number to both scores leaves the result unchanged. With identical values the output cannot reveal the weights.

## 4. When is inverted attention more expensive?

If the number of channels exceeds the lookback length then $C^2>L^2$. This compares only the attention scores, excluding projections.

### How many scores do eight channels and 96 dates need?

Time tokens need 9216. With nonoverlapping length-12 patches there are eight patches per channel, so 512 scores across channels. Variable tokens need 64.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Patch length | local aggregation | too many tokens | few patch comparisons |

**Strength.** Token choices expose different useful dependencies.

**Assumptions and limitations.** Large context does not imply useful evidence. Compare against simple linear baselines.

**Time and space.** Dense attention with N tokens takes $O(N^2d)$ work and $O(N^2)$ score space per head at equal widths.

## 6. Experiment

Recover the worked attention weights from scores, mask later tokens, then vary lookback length at a fixed sensor count and compare score counts.

<details>
<summary>Worked solution</summary>

A longer history expands the temporal grid. The inverted grid stays fixed but its input projection still sees more samples.

</details>

## 7. Problem set

1. When is inverted attention more expensive?
2. How many scores do eight channels and 96 dates need?
3. Recover the worked attention weights from scores, mask later tokens, then vary lookback length at a fixed sensor count and compare score counts.

[Open the problem set](../notebooks/20_temporal_transformers.ipynb) · [Temporal Convolutional Networks](../notes/18_tcn.md) · [S-Mamba](../notes/26_s_mamba.md)

Further reading · [Informer](https://arxiv.org/abs/2012.07436) · [Autoformer](https://arxiv.org/abs/2106.13008) · [FEDformer](https://arxiv.org/abs/2201.12740) · [PatchTST](https://arxiv.org/abs/2211.14730) · [iTransformer](https://arxiv.org/abs/2310.06625)
