# 07.4l · Prompt Compression

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/42_prompt_compression.md) · [Lecture](../lectures/42_prompt_compression.md) · [Notebook](../notebooks/42_prompt_compression.ipynb)

**Syllabus coverage.** Prompt Compression (LLMLingua, RECOMP)

## 1. What can be removed from a prompt without losing the answer?

Compression tries to preserve useful evidence under a token budget. LLMLingua uses estimated token importance and budget allocation. RECOMP learns to select or summarize retrieved evidence and can supply no extra context when retrieval is unhelpful.

![query and text → score evidence → enforce budget → compressed prompt](../diagrams/42_prompt_compression.svg)

Set a hard input budget and mark required instructions and evidence. Score the remaining text, select or rewrite chunks and test whether the shortened prompt preserves the answer and its sources.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H$ | T by d input rows |
| $S$ | k by T selector |
| $m$ | T keep indicators |
| $u,c$ | utility and cost columns |
| $B$ | budget |
| $H'$ | selected rows ordered as in the original |
| $F(i,b)$ | best utility through chunk i at available budget b |

$$
H'=SH,\quad m=S^\top\mathbf1,\qquad \max_{m\in\{0,1\}^T} u^\top m\ \text{ subject to }\ c^\top m\le B\tag{1}
$$

Assume each input is selected at most once, in original order. With unit costs and an upper budget, retain at most $\lfloor B\rfloor$ chunks of largest positive utility. A negative-utility chunk can always be omitted. For positive integer costs let $F(i,b)$ be the best utility using the first $i$ chunks and budget $b$.

$$
F(i,b)=\max\{F(i-1,b),u_i+F(i-1,b-c_i)\}\tag{2}
$$

Start with zero for no chunks. Omit the second term if the chunk does not fit. The additive model misses interactions such as retaining a claim while dropping its negation. Abstractive summaries need factual checks.

## 3. A worked example

Use **Keep rows** as the left matrix and **Chunk features** as the right. Predict the shape of **Short prompt** and compute the top-left entry.

![Keep rows times Chunk features gives Short prompt](../diagrams/matrix/42_prompt_compression.svg)

$$
\begin{bmatrix}1&0&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}=\begin{bmatrix}1&0\\1&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0) + (0)(1)=1$. Two rows remain. The omitted middle row was the sole isolated second-feature cue even though the third still contains that feature.

## 4. When can greedy utility fail?

At budget four, a cost-four item worth five loses to two cost-two items worth three each. Ranking by individual utility takes the inferior item.

### How much evidence is actually retained?

Keeping 200 of 1000 tokens gives compression factor five. If those 200 tokens preserve only three of five required facts, evidence recall is $3/5=0.6$. Compare compression methods at equal evidence recall as well as equal token count.

### Why the recurrence is exact

Take an optimal subset among chunks $1,\dots,i$. If it omits chunk $i$, its value is at most $F(i-1,b)$. If it includes that chunk, deleting it leaves a feasible subset for $F(i-1,b-c_i)$. Conversely the best subset from the first case, or an optimal smaller subset with chunk $i$ appended, attains its branch value. This proves the recurrence by induction from $F(0,b)=0$. Reading both branches from the previous row prevents reuse of the same chunk.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Token budget | retained content | missing evidence | little saving |

**Strength.** Shorter prompts reduce prefill work.

**Assumptions and limitations.** Evaluate downstream answers and source coverage alongside compression ratio.

**Time and space.** Integer-budget search takes $O(TB)$ work and $O(B)$ value space with rolling rows.

## 6. Experiment

Implement the budget recurrence and vary available tokens for three short evidence chunks.

<details>
<summary>Interpret the diagnostic</summary>

The best value at budget four is six. More budget must never reduce the optimum.

</details>

## 7. Problem set

1. When can greedy utility fail?
2. Use **Keep rows** as the left matrix and **Chunk features** as the right. Predict the shape of **Short prompt** and compute the top-left entry.
3. Implement the budget recurrence and vary available tokens for three short evidence chunks.

[Open the problem set](../notebooks/42_prompt_compression.ipynb) · [Retrieval-Augmented Generation](../notes/31_rag.md) · [Long Context Handling](../notes/35_long_context.md)

Further reading · [LLMLingua](https://arxiv.org/abs/2310.05736) · [RECOMP](https://arxiv.org/abs/2310.04408)
