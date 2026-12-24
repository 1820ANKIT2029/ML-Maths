# 07.2g · GloVe

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/15_glove.md) · [Lecture](../lectures/15_glove.md) · [Notebook](../notebooks/15_glove.ipynb)

**Syllabus coverage.** GloVe

## 1. What information is hidden in ratios of co-occurrence counts?

GloVe fits vectors to global word–context counts. If “ice” appears much more often with “cold” than “steam” does, a difference of vectors can encode that contrast.

![word windows → count context pairs → log positive counts → weighted fit](../diagrams/15_glove.svg)

Accumulate co-occurrences from training windows. Keep positive entries, assign confidence weights and update the word vector, context vector and two biases for each retained pair.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | V by V co-occurrence counts |
| $W,U$ | V by d word and context matrices |
| $b,c$ | word and context biases |
| $f$ | count weight |
| $S$ | V by V fitted log-count matrix |
| $w_i,u_j$ | word and context rows written as columns |

$$
S=WU^\top+b\mathbf1^\top+\mathbf1c^\top,\qquad L=\sum_{X_{ij}>0} f(X_{ij})(S_{ij}-\log X_{ij})^2\tag{1}
$$

For positive counts use $f(x)=\min(1,(x/x_{\max})^\alpha)$ with threshold $x_{\max}>0$ and exponent $\alpha>0$. Differentiating a squared residual multiplies it by twice the corresponding context vector.

$$
\nabla_{w_i}L=2\sum_{j:X_{ij}>0} f(X_{ij})(S_{ij}-\log X_{ij})u_j\tag{2}
$$

Subtract two fitted scores at the same context. Its bias cancels, leaving $(w_i-w_k)^\top u_j+b_i-b_k\approx\log(X_{ij}/X_{kj})$. Row totals matter when interpreting counts as probabilities.

## 3. A worked example

Use **Word rows** as the left matrix and **Context transpose** as the right. Predict the shape of **Fitted log scores** and compute the top-left entry.

![Word rows times Context transpose gives Fitted log scores](../diagrams/matrix/15_glove.svg)

$$
\begin{bmatrix}1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&2\end{bmatrix}=\begin{bmatrix}2&0\\0&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(0)=2$. At zero biases the first context favors word one by two log units. The implied count ratio is $e^2$.

## 4. Are the vectors uniquely identified?

For any orthogonal $R$, replacing both tables by $WR,UR$ preserves $WU^\top$ since $RR^\top=I$. Individual axes can rotate.

### How does doubling a count change a target?

A positive count changing from $x$ to $2x$ shifts its target by $\log(2x)-\log x=\log2$. If every count in one row doubles, a row bias increase of $\log2$ absorbs that target shift, though confidence weights may change.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Count cap | weight saturation | rare pairs dominate | frequent pairs dominate |

**Strength.** Global statistics can be reused across epochs.

**Assumptions and limitations.** Zero counts are missing from the loss. Avoid taking their logarithms.

**Time and space.** With $m$ observed pairs an epoch costs $O(md)$ and storage $O(m+Vd)$.

## 6. Experiment

Fit one word row to two positive context counts with fixed context vectors. Compare uniform and count-weighted errors.

<details>
<summary>Interpret the diagnostic</summary>

With a small learning rate both fits improve. The rare coordinate moves more slowly when downweighted.

</details>

## 7. Problem set

1. Are the vectors uniquely identified?
2. Use **Word rows** as the left matrix and **Context transpose** as the right. Predict the shape of **Fitted log scores** and compute the top-left entry.
3. Fit one word row to two positive context counts with fixed context vectors. Compare uniform and count-weighted errors.

[Open the problem set](../notebooks/15_glove.ipynb) · [Word2Vec](../notes/14_word2vec.md) · [FastText](../notes/16_fasttext.md)

Further reading · [GloVe](https://aclanthology.org/D14-1162/)
