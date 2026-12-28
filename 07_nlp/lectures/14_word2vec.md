# 07.2f · Word2Vec

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/14_word2vec.md) · [Lecture](../lectures/14_word2vec.md) · [Notebook](../notebooks/14_word2vec.ipynb)

**Syllabus coverage.** Word2Vec (Skip-gram, CBOW)

## 1. How do nearby words teach a model meaning without manual labels?

Skip-gram predicts nearby words from a center. Continuous bag of words (CBOW) reverses this direction by averaging neighboring vectors to predict the center. Sliding a window yields training pairs.

![word window → context or center → dot products → prediction error](../diagrams/14_word2vec.svg)

Make training examples by moving a context window over each sentence. Select an input embedding, score candidate outputs and move the observed target upward relative to competing words.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $E,U$ | V by d input and output tables |
| $x,y$ | one-hot input and target columns |
| $h$ | d hidden values |
| $p$ | V output probabilities |
| $V,d$ | vocabulary size and embedding width |
| $L$ | single-target negative log likelihood |

$$
h=E^\top x,\quad p=\operatorname{softmax}(Uh),\qquad L=-y^\top\log p\tag{1}
$$

For CBOW replace $x$ by the mean of context indicators. For skip-gram add one loss per context target. Differentiating the log normalizer gives $p$ and the target term contributes $-y$.

$$
\nabla_U L=(p-y)h^\top,\qquad \nabla_E L=x[U^\top(p-y)]^\top\tag{2}
$$

Indeed $dL=(p-y)^\top[(dU)h+U(dE)^\top x]$. Reading off the coefficients of $dU$ and $dE$ gives the two outer products. Only selected input rows receive a gradient. Negative sampling replaces full vocabulary prediction with binary discrimination of observed and sampled pairs using logistic scores.

## 3. A worked example

Use **Output table** as the left matrix and **Center vector** as the right. Predict the shape of **Context logits** and compute the top-left entry.

![Output table times Center vector gives Context logits](../diagrams/matrix/14_word2vec.svg)

$$
\begin{bmatrix}1&0\\0&1\\-1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}2\\1\\-2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(1)=2$. Logits are 2, 1 and −2. The odds of the first context versus the second are $e$ before an update.

## 4. Where does the CBOW gradient go?

For a mean of $m$ vectors each occurrence receives the hidden derivative divided by $m$. Repeated context words accumulate multiple shares.

### How much does one negative example move the input?

For negative context vector $u$ and score $s=u^\top h$, the loss $\log(1+e^s)$ gives derivative $\sigma(s)u$ in $h$. At score zero a descent step subtracts $\eta u/2$, pushing the input away from this context.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Window radius | context span | few examples | topic overwhelms syntax |

**Strength.** Unlabeled text supplies training signals.

**Assumptions and limitations.** One vector per type mixes senses. Do not treat negative-sampling scores as normalized probabilities.

**Time and space.** Full softmax costs $O(Vd)$ per pair and $O(Vd)$ storage. With $k$ negatives the sampled loss costs $O(kd)$.

## 6. Experiment

Freeze output vectors and move the center toward the second context by cross-entropy descent.

<details>
<summary>Interpret the diagnostic</summary>

The target probability should rise and loss should fall. Observe how the dot products change together.

</details>

## 7. Problem set

1. Where does the CBOW gradient go?
2. Use **Output table** as the left matrix and **Center vector** as the right. Predict the shape of **Context logits** and compute the top-left entry.
3. Freeze output vectors and move the center toward the second context by cross-entropy descent.

[Open the problem set](../notebooks/14_word2vec.ipynb) · [GloVe](../notes/15_glove.md) · [FastText](../notes/16_fasttext.md)

Further reading · [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
